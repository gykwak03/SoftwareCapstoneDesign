"""Cache frozen text representations for questions/options; never encode targets."""
import argparse
from pathlib import Path
from scripts.schema import aibl_questions, options, schema_hash

TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def encode_schema(questions, model_id=TEXT_MODEL, revision=None, device="cpu"):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    encoder = AutoModel.from_pretrained(model_id, revision=revision, trust_remote_code=False).to(device).eval()
    encoder.requires_grad_(False)
    def encode(texts):
        batch = tokenizer(texts, padding=True, truncation=False, return_tensors="pt").to(device)
        limit = getattr(encoder.config, "max_position_embeddings", 512)
        if batch["input_ids"].shape[1] > limit:
            raise ValueError("schema text exceeds the text encoder context; do not silently truncate options")
        with torch.inference_mode():
            hidden = encoder(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            return torch.nn.functional.normalize(pooled.float(), dim=-1).cpu()
    question_vectors, contexts, lexical, ids, kinds = [], [], [], [], []
    for key, question in questions.items():
        opts = options(question)
        descriptions = [text for _, text in opts]
        instruction = question["instructions"]
        question_vectors.append(encode([instruction])[0])
        contexts.append(encode([f"Question: {instruction} Answer option: {text}" for text in descriptions]))
        lexical.append(encode(descriptions))
        ids.append([identifier for identifier, _ in opts])
        kinds.append({"noul": 0, "choice": 1, "score": 2}[question["type"]])
    return {"format": "frozen-schema-text-v1", "questions": list(questions), "option_ids": ids,
            "schema_hash": schema_hash(questions), "model_id": model_id,
            "revision": getattr(encoder.config, "_commit_hash", None) or revision,
            "question_vectors": torch.stack(question_vectors), "option_contexts": contexts,
            "option_lexical": lexical, "type_ids": torch.tensor(kinds)}

def load_schema(path, questions=None):
    import torch
    questions = aibl_questions() if questions is None else questions
    data = torch.load(path, map_location="cpu", weights_only=True)
    expected_ids = [[k for k, _ in options(q)] for q in questions.values()]
    if data.get("format") != "frozen-schema-text-v1" or data.get("schema_hash") != schema_hash(questions):
        raise ValueError("text cache was built for a different question schema")
    if data["questions"] != list(questions) or data["option_ids"] != expected_ids:
        raise ValueError("text cache option order differs from canonical labels")
    width = data["question_vectors"].shape[1]
    if data["question_vectors"].shape != (len(questions), width) or data["type_ids"].tolist() != [
            {"noul": 0, "choice": 1, "score": 2}[q["type"]] for q in questions.values()]:
        raise ValueError("invalid question vectors or type IDs")
    for vectors, ids in zip(data["option_contexts"], expected_ids):
        if vectors.shape != (len(ids), width) or not torch.isfinite(vectors).all():
            raise ValueError("invalid option context vectors")
    if len(data["option_contexts"]) != len(questions) or len(data["option_lexical"]) != len(questions):
        raise ValueError("invalid number of option vectors")
    if not torch.isfinite(data["question_vectors"]).all():
        raise ValueError("non-finite question vectors")
    for vectors, ids in zip(data["option_lexical"], expected_ids):
        if vectors.shape != (len(ids), width) or not torch.isfinite(vectors).all():
            raise ValueError("invalid lexical vectors")
    return data

def main():
    from aibl_cohort import COHORTS, load_cohort_spec

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", choices=COHORTS, default="AIBL")
    parser.add_argument("--labels", type=Path, help="typed JSONL for the selected cohort schema")
    parser.add_argument("--text-model", default=TEXT_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists; choose a new schema cache")
    try:
        spec = load_cohort_spec(args.cohort, args.labels)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    import torch
    data = encode_schema(spec.questions, args.text_model, args.revision, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.output)
    print(f"Saved frozen question/option embeddings to {args.output}")

if __name__ == "__main__":
    main()
