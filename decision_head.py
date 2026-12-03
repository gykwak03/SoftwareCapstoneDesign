"""CLEF JointSchemaHead architecture adapted to MRI memory and frozen schema text.

Architecture source: Cloudflare/clef joint_schema_model.py (Apache-2.0).
LLM hidden states and LM output embeddings are replaced by Neuro-JEPA spatial
tokens and frozen text representations. This does not load CLEF's LLM weights.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from scripts.schema import QUESTION_IDS

CLEF_SCORING = "clef_sigmoid"
LEGACY_SCORING = "legacy_tanh"

class EvidenceRoutingLayer(nn.Module):
    def __init__(self, width, heads, feedforward, dropout=0.):
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(nn.Linear(width, feedforward), nn.GELU(), nn.Dropout(dropout),
                                         nn.Linear(feedforward, width), nn.Dropout(dropout))
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, memory, padding_mask):
        normalized = self.memory_norm(memory)
        routed, _ = self.attention(self.query_norm(queries), normalized, normalized,
                                   key_padding_mask=padding_mask, need_weights=False)
        queries = queries + self.dropout(routed)
        return queries + self.feedforward(self.feedforward_norm(queries))

class JointSchemaHead(nn.Module):
    def __init__(self, input_width, text_width, width=1024, routing_layers=2,
                 layers=4, heads=16, feedforward=4096, dropout=0., scoring_mode=CLEF_SCORING):
        super().__init__()
        if min(width, input_width, text_width, heads, feedforward) < 1 or width % heads or min(routing_layers, layers) < 1:
            raise ValueError("invalid JointSchemaHead dimensions")
        if scoring_mode not in (CLEF_SCORING, LEGACY_SCORING):
            raise ValueError(f"unknown JointSchemaHead scoring mode: {scoring_mode}")
        self.scoring_mode = scoring_mode
        self.config = dict(input_width=input_width, text_width=text_width, width=width, routing_layers=routing_layers,
                           layers=layers, heads=heads, feedforward=feedforward, dropout=dropout,
                           scoring_mode=scoring_mode)
        self.hidden_norm = nn.LayerNorm(input_width)
        self.memory_projection = nn.Linear(input_width, width, bias=False)
        self.global_projection = nn.Linear(input_width, width, bias=False)
        self.question_projection = nn.Linear(text_width, width, bias=False)
        self.option_question_projection = nn.Linear(text_width, width, bias=False)
        self.option_context_projection = nn.Linear(text_width, width, bias=False)
        self.option_lexical_projection = nn.Linear(text_width, width, bias=False)
        self.type_embedding = nn.Embedding(3, width)
        self.evidence_layers = nn.ModuleList([
            EvidenceRoutingLayer(width, heads, feedforward, dropout) for _ in range(routing_layers)])
        self.option_summary_norm = nn.LayerNorm(width)
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(width, heads, feedforward, dropout, activation="gelu",
                                       batch_first=True, norm_first=True) for _ in range(layers)])
        self.field_norm, self.option_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.residual_scorer = nn.Sequential(nn.Linear(4 * width, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, 1))
        self.prior_logit_scale = nn.Parameter(torch.zeros(()))
        self.joint_logit_scale = nn.Parameter(torch.zeros(()))
        self.residual_gate = nn.Parameter(torch.zeros(()))

    def forward(self, tokens, padding_mask, question_vectors, contexts, lexical, type_ids):
        if tokens.ndim != 3 or padding_mask.shape != tokens.shape[:2] or padding_mask.all(dim=1).any():
            raise ValueError("expected nonempty [batch, tokens, width] MRI memory")
        hidden = self.hidden_norm(tokens)
        memory = self.memory_projection(hidden)
        valid = (~padding_mask).unsqueeze(-1)
        global_vector = self.global_projection((hidden * valid).sum(1) / valid.sum(1))
        base_fields = self.question_projection(question_vectors)
        counts = [len(values) for values in contexts]
        option_queries = torch.cat([
            self.option_context_projection(context) + self.option_lexical_projection(words)
            + self.option_question_projection(question_vectors[i]).unsqueeze(0)
            for i, (context, words) in enumerate(zip(contexts, lexical))], dim=0)
        routed = option_queries.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        for layer in self.evidence_layers:
            routed = layer(routed, memory, padding_mask)
        split_options = routed.split(counts, dim=1)
        summaries = []
        for field, values in zip(base_fields, split_options):
            weights = torch.softmax((values * field).sum(-1) / math.sqrt(values.shape[-1]), dim=1)
            summaries.append((weights.unsqueeze(-1) * values).sum(1))
        fields = (base_fields.unsqueeze(0) + self.option_summary_norm(torch.stack(summaries, dim=1))
                  + global_vector.unsqueeze(1) + self.type_embedding(type_ids).unsqueeze(0))
        for layer in self.layers:
            fields = layer(fields, memory, memory_key_padding_mask=padding_mask)
        fields = self.field_norm(fields)
        outputs = []
        for i, (values, words) in enumerate(zip(split_options, lexical)):
            anchor = F.normalize(base_fields[i].unsqueeze(0) + global_vector, dim=-1)
            word_vectors = F.normalize(self.option_lexical_projection(words), dim=-1)
            prior = self.prior_logit_scale.clamp(max=math.log(100.)).exp() * (anchor @ word_vectors.T)
            values = self.option_norm(values)
            field = fields[:, i:i + 1].expand_as(values)
            cosine = F.cosine_similarity(field, values, dim=-1)
            features = torch.cat([field, values, field * values, (field - values).abs()], dim=-1)
            residual = self.residual_scorer(features).squeeze(-1)
            scaled_cosine = self.joint_logit_scale.clamp(max=math.log(100.)).exp() * cosine
            if self.scoring_mode == CLEF_SCORING:
                outputs.append(prior + self.residual_gate.sigmoid() * (scaled_cosine + residual))
            else:
                outputs.append(prior + scaled_cosine + self.residual_gate.tanh() * residual)
        return outputs

class AIBLDecisionModel(nn.Module):
    def __init__(self, input_width, schema, **head_config):
        super().__init__()
        self.question_ids = list(schema["questions"])
        self.register_buffer("question_vectors", schema["question_vectors"].clone())
        self.register_buffer("type_ids", schema["type_ids"].clone())
        for i, (context, lexical) in enumerate(zip(schema["option_contexts"], schema["option_lexical"])):
            self.register_buffer(f"context_{i}", context.clone())
            self.register_buffer(f"lexical_{i}", lexical.clone())
        self.head = JointSchemaHead(input_width, self.question_vectors.shape[1], **head_config)

    def forward(self, tokens, padding_mask, shuffle_choice_options=False):
        contexts = [getattr(self, f"context_{i}") for i in range(len(self.question_ids))]
        lexical = [getattr(self, f"lexical_{i}") for i in range(len(self.question_ids))]
        permutations = [torch.randperm(len(c), device=c.device) if shuffle_choice_options and self.type_ids[i] == 1
                        else torch.arange(len(c), device=c.device) for i, c in enumerate(contexts)]
        outputs = self.head(tokens, padding_mask, self.question_vectors,
                            [c[p] for c, p in zip(contexts, permutations)],
                            [c[p] for c, p in zip(lexical, permutations)], self.type_ids)
        return {key: values[:, p.argsort()] for key, values, p in zip(self.question_ids, outputs, permutations)}

class AIBLLinearDiagnosisModel(nn.Module):
    """Linear baseline on the mean of the valid frozen MRI tokens."""
    def __init__(self, input_width, num_classes):
        super().__init__()
        self.config = dict(input_width=input_width, num_classes=num_classes)
        self.classifier = nn.Linear(input_width, num_classes)

    def forward(self, tokens, padding_mask, shuffle_choice_options=False):
        valid = (~padding_mask).unsqueeze(-1)
        pooled = tokens.masked_fill(~valid, 0).sum(1) / valid.sum(1)
        return {"diagnosis": self.classifier(pooled)}

class TokenDataset(Dataset):
    def __init__(self, scans, feature_dir, width=None, pool_tokens=False):
        self.scans, self.feature_dir = scans, feature_dir
        self.width = width if width is not None else self.read_tokens(scans[0]).shape[1]
        self.pooled = (np.stack([self.read_tokens(scan).mean(axis=0, keepdims=True) for scan in scans])
                       if pool_tokens else None)

    def read_tokens(self, scan):
        path = self.feature_dir / f"{scan.image_id}.npy"
        values = np.load(path, allow_pickle=False)
        if values.ndim != 2 or min(values.shape) < 1 or values.dtype.kind != "f" or not np.isfinite(values).all():
            raise ValueError(f"{path}: expected finite floating-point [tokens, width]")
        return values.astype(np.float32, copy=False)

    def __len__(self):
        return len(self.scans)

    def __getitem__(self, index):
        scan = self.scans[index]
        values = self.read_tokens(scan) if self.pooled is None else self.pooled[index]
        if values.shape[1] != self.width:
            raise ValueError("inconsistent encoder feature width")
        return torch.from_numpy(values), torch.tensor(scan.labels)

class NeuroJepaDecisionModel(nn.Module):
    """One MRI encoder call followed by one decision head call."""
    def __init__(self, encoder, decision_model):
        super().__init__()
        self.encoder = encoder.eval().requires_grad_(False)
        self.decision_model = decision_model

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, volume):
        with torch.no_grad():
            output = self.encoder(volume)
            tokens = output[0] if isinstance(output, (tuple, list)) else output
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 3 or tokens.shape[0] != volume.shape[0] or not torch.isfinite(tokens).all():
            raise ValueError("invalid Neuro-JEPA spatial tokens")
        mask = torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        return self.decision_model(tokens, mask)

def collate(rows):
    values, labels = zip(*rows)
    tokens = pad_sequence(values, batch_first=True)
    lengths = torch.tensor([len(item) for item in values])
    mask = torch.arange(tokens.shape[1])[None, :] >= lengths[:, None]
    return tokens, mask, torch.stack(labels)

def decision_loss(outputs, labels, question_ids, diagnosis_weights=None, label_questions=QUESTION_IDS):
    losses = []
    for key in question_ids:
        i = label_questions.index(key)
        observed = labels[:, i] >= 0
        if observed.any():
            weights = diagnosis_weights if key == "diagnosis" else None
            logits, targets = outputs[key][observed], labels[observed, i]
            if weights is None:
                losses.append(F.cross_entropy(logits, targets))
            else:
                # Divide by sample count so weights also affect single-class batches.
                losses.append(F.cross_entropy(logits, targets, weight=weights, reduction="none").mean())
    if not losses:
        raise ValueError("batch has no observed targets")
    return torch.stack(losses).mean()
