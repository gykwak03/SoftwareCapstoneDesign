"""Train/evaluate the MRI-adapted CLEF JointSchemaHead on five AIBL questions."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
from aibl_cohort import cohort_counts, read_scans, split_scans
from scripts.schema import AIBL_VERSION, QUESTION_IDS

def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def select_features(splits, feature_dir, allow_missing):
    selected, missing = {}, {}
    for name, scans in splits.items():
        labeled = [s for s in scans if any(x >= 0 for x in s.labels)]
        selected[name] = [s for s in labeled if (feature_dir / f"{s.image_id}.npy").is_file()]
        missing[name] = len(labeled) - len(selected[name])
    if any(missing.values()) and not allow_missing:
        raise ValueError(f"missing labeled MRI tokens by split: {missing}")
    if any(not scans for scans in selected.values()):
        raise ValueError("all three participant splits require labeled tokens")
    if {s.diagnosis for s in selected["train"] if s.diagnosis >= 0} != {0, 1, 2}:
        raise ValueError("training requires CN, MCI and AD scans")
    for i, key in enumerate(QUESTION_IDS):
        if not any(s.labels[i] >= 0 for s in selected["train"]):
            raise ValueError(f"no training labels for {key}")
    return selected, missing

def collect(model, loader, device):
    import numpy as np
    import torch
    chunks, labels, forward_seconds = {key: [] for key in QUESTION_IDS}, [], 0.
    model.eval()
    with torch.inference_mode():
        for tokens, mask, targets in loader:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            outputs = model(tokens.to(device), mask.to(device))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            forward_seconds += time.perf_counter() - start
            for key in QUESTION_IDS:
                chunks[key].append(outputs[key].float().cpu().numpy())
            labels.append(targets.numpy())
    return {key: np.concatenate(values) for key, values in chunks.items()}, np.concatenate(labels), forward_seconds

def fit(args, splits):
    if args.output.exists():
        raise ValueError("output directory exists; choose a new run directory")
    if not args.features.is_dir():
        raise ValueError("feature directory does not exist")
    feature_manifest = args.features / "feature_manifest.json"
    if feature_manifest.is_file():
        provenance = json.loads(feature_manifest.read_text(encoding="utf-8"))
        if provenance.get("encoder_kind") != "neuro-jepa":
            raise ValueError("features were not exported with the Neuro-JEPA extractor")
        if provenance.get("finalized") is not True or not provenance.get("checkpoint_sha256"):
            raise ValueError("Neuro-JEPA extraction is incomplete or lacks a checkpoint fingerprint")
    elif args.allow_unverified_features:
        provenance = {"encoder_kind": "unverified", "reason": "explicit test/legacy feature override"}
    else:
        raise ValueError("missing feature_manifest.json; extract Neuro-JEPA tokens first")
    usable, missing = select_features(splits, args.features, args.allow_missing_features)
    if provenance["encoder_kind"] == "neuro-jepa":
        for scans in usable.values():
            for scan in scans:
                entry = provenance.get("images", {}).get(scan.image_id)
                if entry is None or file_hash(args.features / f"{scan.image_id}.npy") != entry.get("sha256"):
                    raise ValueError(f"token file is untracked or changed: {scan.image_id}")
    import torch
    from torch.utils.data import DataLoader
    from schema_text import load_schema
    from decision_head import AIBLDecisionModel, TokenDataset, collate, decision_loss
    from aibl_metrics import evaluate, fit_temperatures, validation_loss
    torch.manual_seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    schema = load_schema(args.schema_embeddings)
    training = TokenDataset(usable["train"], args.features)
    loaders = {name: DataLoader(training if name == "train" else TokenDataset(scans, args.features, training.width),
                                batch_size=args.batch_size, shuffle=name == "train", collate_fn=collate)
               for name, scans in usable.items()}
    head_config = dict(width=args.width, routing_layers=args.routing_layers, layers=args.layers,
                       heads=args.heads, feedforward=args.feedforward, dropout=args.dropout)
    model = AIBLDecisionModel(training.width, schema, **head_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    best, best_state, history = float("inf"), None, []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for tokens, mask, labels in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(tokens.to(device), mask.to(device), shuffle_choice_options=True)
            loss = decision_loss(outputs, labels.to(device), QUESTION_IDS)
            if not torch.isfinite(loss):
                raise ValueError("non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        validation, labels, _ = collect(model, loaders["validation"], device)
        score = validation_loss(validation, labels)
        history.append({"epoch": epoch, "validation_loss": score})
        print(f"epoch {epoch:03d} validation loss {score:.5f}", flush=True)
        if score < best:
            best, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
    if best_state is None:
        raise ValueError("no finite validation checkpoint")
    model.load_state_dict(best_state)
    validation, labels, _ = collect(model, loaders["validation"], device)
    temperatures = fit_temperatures(validation, labels)
    logits, labels, seconds = collect(model, loaders["test"], device)
    model_name = ("Neuro-JEPA" if provenance["encoder_kind"] == "neuro-jepa" else "Unverified encoder features")
    report = {"model": model_name + " + MRI-adapted CLEF JointSchemaHead", "head_config": model.head.config,
              "label_schema": AIBL_VERSION, "seed": args.seed, "best_epoch": best_epoch,
              "labels_sha256": file_hash(args.labels), "schema_cache_sha256": file_hash(args.schema_embeddings),
              "text_encoder": {k: schema[k] for k in ("model_id", "revision", "schema_hash")},
              "encoder": {k: v for k, v in provenance.items() if k != "images"}, "missing_labeled_features": missing,
              "splits": {name: cohort_counts(scans) for name, scans in usable.items()},
              "temperatures": temperatures, "test_raw": evaluate(logits, labels),
              "test_calibrated": evaluate(logits, labels, temperatures), "history": history,
              "runtime": {"device": str(device), "training_wall_seconds": time.perf_counter() - started,
                          "test_head_and_transfer_seconds": seconds, "test_scans": len(labels),
                          "head_ms_per_scan": seconds * 1000 / len(labels),
                          "includes_mri_encoding": False,
                          "peak_training_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}}
    args.output.mkdir(parents=True)
    write_json(args.output / "metrics.json", report)
    write_json(args.output / "split_ids.json", {name: [s.image_id for s in scans] for name, scans in splits.items()})
    torch.save({"format": "aibl-joint-schema-head-v1", "head_config": model.head.config,
                "schema": schema, "state_dict": model.cpu().state_dict(), "temperatures": temperatures,
                "encoder": {k: v for k, v in provenance.items() if k != "images"},
                "label_schema": AIBL_VERSION}, args.output / "decision_head.pt")
    print(f"Saved held-out five-question metrics to {args.output}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "fit"):
        command = commands.add_parser(name)
        command.add_argument("--labels", type=Path, required=True)
        command.add_argument("--seed", type=int, default=17)
    command.add_argument("--features", type=Path, required=True)
    command.add_argument("--schema-embeddings", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--epochs", type=int, default=25)
    command.add_argument("--batch-size", type=int, default=4)
    command.add_argument("--learning-rate", type=float, default=1e-4)
    command.add_argument("--weight-decay", type=float, default=.01)
    command.add_argument("--device", default="auto")
    command.add_argument("--width", type=int, default=1024)
    command.add_argument("--routing-layers", type=int, default=2)
    command.add_argument("--layers", type=int, default=4)
    command.add_argument("--heads", type=int, default=16)
    command.add_argument("--feedforward", type=int, default=4096)
    command.add_argument("--dropout", type=float, default=0.)
    command.add_argument("--allow-missing-features", action="store_true")
    command.add_argument("--allow-unverified-features", action="store_true", help="explicit synthetic/legacy cache override")
    args = parser.parse_args()
    try:
        scans = read_scans(args.labels)
        splits = split_scans(scans, args.seed)
        if args.command == "inspect":
            print(json.dumps({"cohort": cohort_counts(scans), **{name: cohort_counts(s) for name, s in splits.items()}}, indent=2))
        else:
            if min(args.epochs, args.batch_size) < 1 or not 0 < args.learning_rate < float("inf"):
                raise ValueError("epochs, batch size and learning rate must be positive and finite")
            if not 0 <= args.dropout < 1 or not 0 <= args.weight_decay < float("inf"):
                raise ValueError("invalid dropout or weight decay")
            fit(args, splits)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")

if __name__ == "__main__":
    main()
