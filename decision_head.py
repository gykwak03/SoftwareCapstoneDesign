"""Single-pass AIBL decision head on frozen MRI encoder tokens."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from aibl_cohort import CDR


class DecisionHead(nn.Module):
    def __init__(self, input_width, hidden_width=64):
        super().__init__()
        self.projection = nn.Linear(input_width, hidden_width)
        self.queries = nn.Parameter(torch.randn(3, hidden_width) * 0.02)
        self.attention = nn.MultiheadAttention(hidden_width, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(hidden_width)
        self.condition = nn.Linear(hidden_width, 2)
        self.subtype = nn.Linear(hidden_width, 2)
        self.cdr = nn.Linear(hidden_width, 2 * len(CDR))

    def forward(self, tokens, padding_mask):
        encoded = self.projection(tokens)
        queries = self.queries.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        attended, _ = self.attention(
            queries, encoded, encoded, key_padding_mask=padding_mask, need_weights=False
        )
        condition, diagnosis, severity = self.norm(queries + attended).unbind(dim=1)
        return self.condition(condition), self.subtype(diagnosis), self.cdr(severity).reshape(-1, 2, len(CDR))


class TokenDataset(Dataset):
    def __init__(self, scans, feature_dir, width=None):
        self.scans = scans
        self.feature_dir = feature_dir
        self.width = width if width is not None else self.read_tokens(scans[0]).shape[1]

    def read_tokens(self, scan):
        path = self.feature_dir / f"{scan.image_id}.npy"
        values = np.load(path, allow_pickle=False)
        if values.ndim != 2 or min(values.shape) < 1 or values.dtype.kind != "f":
            raise ValueError(f"{path}: expected nonempty floating point [tokens, width]")
        values = values.astype(np.float32, copy=False)
        if not np.isfinite(values).all():
            raise ValueError(f"{path}: non-finite encoder tokens")
        return values

    def __len__(self):
        return len(self.scans)

    def __getitem__(self, index):
        scan = self.scans[index]
        tokens = self.read_tokens(scan)
        if tokens.shape[1] != self.width:
            raise ValueError(f"{scan.image_id}: expected encoder width {self.width}, got {tokens.shape[1]}")
        return torch.from_numpy(tokens), scan.diagnosis, scan.cdr


def collate(rows):
    values, diagnosis, cdr = zip(*rows)
    tokens = pad_sequence(values, batch_first=True)
    lengths = torch.tensor([item.shape[0] for item in values])
    padding_mask = torch.arange(tokens.shape[1])[None, :] >= lengths[:, None]
    return tokens, padding_mask, torch.tensor(diagnosis), torch.tensor(cdr)


def decision_loss(outputs, diagnosis, cdr):
    condition_logits, subtype_logits, cdr_logits = outputs
    disease = diagnosis > 0
    observed = cdr >= 0
    losses = [F.cross_entropy(condition_logits, disease.long())]
    if disease.any():
        losses.append(F.cross_entropy(subtype_logits[disease], diagnosis[disease] - 1))
    if observed.any():
        losses.append(F.cross_entropy(cdr_logits[observed, diagnosis[observed] - 1], cdr[observed]))
    return torch.stack(losses).mean()
