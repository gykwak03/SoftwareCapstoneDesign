"""Train and evaluate AIBL decision heads on frozen Neuro-JEPA tokens."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time
from aibl_cohort import OPTION_IDS, cohort_counts, read_scans, split_scans
from scripts.schema import AIBL_VERSION, QUESTION_IDS

DIAGNOSIS_ONLY = ("diagnosis",)
CHECKPOINT_METRICS = {"diagnosis-macro-f1": "macro_f1", "diagnosis-balanced-accuracy": "balanced_accuracy"}

def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def select_features(splits, feature_dir, allow_missing, question_ids):
    selected, missing = {}, {}
    indices = [QUESTION_IDS.index(key) for key in question_ids]
    for name, scans in splits.items():
        labeled = [s for s in scans if any(s.labels[i] >= 0 for i in indices)]
        selected[name] = [s for s in labeled if (feature_dir / f"{s.image_id}.npy").is_file()]
        missing[name] = len(labeled) - len(selected[name])
    if any(missing.values()) and not allow_missing:
        raise ValueError(f"missing labeled MRI tokens by split: {missing}")
    if any(not scans for scans in selected.values()):
        raise ValueError("all three participant splits require labeled tokens")
    if {s.diagnosis for s in selected["train"] if s.diagnosis >= 0} != set(range(len(OPTION_IDS["diagnosis"]))):
        raise ValueError("training requires CN, MCI and AD scans")
    for key, i in zip(question_ids, indices):
        if not any(s.labels[i] >= 0 for s in selected["train"]):
            raise ValueError(f"no training labels for {key}")
    return selected, missing

def collect(model, loader, device, question_ids):
    import numpy as np
    import torch
    chunks, labels, forward_seconds = {key: [] for key in question_ids}, [], 0.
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
            for key in question_ids:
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
    question_ids = DIAGNOSIS_ONLY if args.objective == "diagnosis" else QUESTION_IDS
    usable, missing = select_features(splits, args.features, args.allow_missing_features, question_ids)
    diagnosis_names = OPTION_IDS["diagnosis"]
    diagnosis_counts = cohort_counts(usable["train"])["questions"]["diagnosis"]["support"]
    if args.select_by in CHECKPOINT_METRICS:
        validation_classes = {scan.diagnosis for scan in usable["validation"] if scan.diagnosis >= 0}
        if len(validation_classes) != len(diagnosis_names):
            raise ValueError(f"{args.select_by} requires CN, MCI and AD in validation; use --select-by validation-loss")
    if provenance["encoder_kind"] == "neuro-jepa":
        for scans in usable.values():
            for scan in scans:
                entry = provenance.get("images", {}).get(scan.image_id)
                if entry is None or file_hash(args.features / f"{scan.image_id}.npy") != entry.get("sha256"):
                    raise ValueError(f"token file is untracked or changed: {scan.image_id}")
    import torch
    from torch.utils.data import DataLoader
    from schema_text import load_schema
    from decision_head import AIBLDecisionModel, AIBLLinearDiagnosisModel, TokenDataset, collate, decision_loss
    from aibl_metrics import evaluate, fit_temperatures, validation_loss
    torch.manual_seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    linear = args.head == "linear"
    schema = None if linear else load_schema(args.schema_embeddings)
    training = TokenDataset(usable["train"], args.features, pool_tokens=linear)
    loaders = {name: DataLoader(training if name == "train" else TokenDataset(scans, args.features, training.width, linear),
                                batch_size=args.batch_size, shuffle=name == "train", collate_fn=collate)
               for name, scans in usable.items()}
    if linear:
        model = AIBLLinearDiagnosisModel(training.width, len(diagnosis_names))
        head_config = model.config
        head_format = "aibl-linear-diagnosis-v1"
        head_name = "mean-pooled linear diagnosis head"
    else:
        model = AIBLDecisionModel(training.width, schema, width=args.width, routing_layers=args.routing_layers,
                                  layers=args.layers, heads=args.heads, feedforward=args.feedforward, dropout=args.dropout)
        head_config = model.head.config
        head_format = "aibl-joint-schema-head-v1"
        head_name = "MRI-adapted CLEF JointSchemaHead"
    model.to(device)
    weights = None
    weight_by_class = None
    if args.diagnosis_weighting == "balanced":
        mean_count = sum(diagnosis_counts.values()) / len(diagnosis_names)
        weight_by_class = {name: mean_count / diagnosis_counts[name] for name in diagnosis_names}
        weights = torch.tensor(list(weight_by_class.values()), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    best, best_state, history = (float("inf"), float("inf")), None, []
    checkpoint_metric = CHECKPOINT_METRICS.get(args.select_by)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for tokens, mask, labels in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(tokens.to(device), mask.to(device), shuffle_choice_options=True)
            loss = decision_loss(outputs, labels.to(device), question_ids, weights)
            if not torch.isfinite(loss):
                raise ValueError("non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        validation, labels, _ = collect(model, loaders["validation"], device, question_ids)
        loss = validation_loss(validation, labels, question_ids)
        if not math.isfinite(loss):
            raise ValueError(f"non-finite validation loss at epoch {epoch}")
        diagnosis = evaluate(validation, labels, question_ids=DIAGNOSIS_ONLY)["questions"]["diagnosis"]
        selection_value = diagnosis[checkpoint_metric] if checkpoint_metric else loss
        score = (-selection_value, diagnosis["negative_log_likelihood"]) if checkpoint_metric else (loss, 0.)
        mci_recall = diagnosis["recall_by_class"]["MCI"]
        history.append({"epoch": epoch, "validation_loss": loss, "selection_value": selection_value,
                        "diagnosis_macro_f1": diagnosis["macro_f1"], "diagnosis_balanced_accuracy": diagnosis["balanced_accuracy"],
                        "mci_recall": mci_recall})
        progress = f"epoch {epoch:03d} validation loss {loss:.5f}"
        if checkpoint_metric:
            progress += f" | {args.select_by}={selection_value:.5f}"
        if mci_recall is not None:
            progress += f" | MCI recall={mci_recall:.1%}"
        print(progress, flush=True)
        if score < best:
            best, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
    if best_state is None:
        raise ValueError("no finite validation checkpoint")
    model.load_state_dict(best_state)
    validation, labels, _ = collect(model, loaders["validation"], device, question_ids)
    temperatures = fit_temperatures(validation, labels, question_ids)
    logits, labels, seconds = collect(model, loaders["test"], device, question_ids)
    model_name = ("Neuro-JEPA" if provenance["encoder_kind"] == "neuro-jepa" else "Unverified encoder features")
    recipe = {"head": args.head, "objective": args.objective, "trained_questions": list(question_ids),
              "diagnosis_weighting": args.diagnosis_weighting, "diagnosis_weights": weight_by_class,
              "select_by": args.select_by, "selected_validation_value": history[best_epoch - 1]["selection_value"],
              "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
              "weight_decay": args.weight_decay}
    report = {"model": model_name + " + " + head_name, "head_config": head_config, "training": recipe,
              "label_schema": AIBL_VERSION, "seed": args.seed, "best_epoch": best_epoch,
              "labels_sha256": file_hash(args.labels),
              "schema_cache_sha256": file_hash(args.schema_embeddings) if schema is not None else None,
              "text_encoder": {k: schema[k] for k in ("model_id", "revision", "schema_hash")} if schema is not None else None,
              "encoder": {k: v for k, v in provenance.items() if k != "images"}, "missing_labeled_features": missing,
              "splits": {name: cohort_counts(scans) for name, scans in usable.items()},
              "temperatures": temperatures, "test_raw": evaluate(logits, labels, question_ids=question_ids),
              "test_calibrated": evaluate(logits, labels, temperatures, question_ids), "history": history,
              "runtime": {"device": str(device), "training_wall_seconds": time.perf_counter() - started,
                          "test_head_and_transfer_seconds": seconds, "test_scans": len(labels),
                          "head_ms_per_scan": seconds * 1000 / len(labels),
                          "includes_mri_encoding": False,
                          "peak_training_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}}
    args.output.mkdir(parents=True)
    write_json(args.output / "metrics.json", report)
    write_json(args.output / "split_ids.json", {name: [s.image_id for s in scans] for name, scans in splits.items()})
    torch.save({"format": head_format, "head_config": head_config, "trained_questions": list(question_ids),
                "diagnosis_option_ids": list(diagnosis_names),
                "schema": schema, "state_dict": model.cpu().state_dict(), "temperatures": temperatures,
                "encoder": {k: v for k, v in provenance.items() if k != "images"},
                "label_schema": AIBL_VERSION}, args.output / "decision_head.pt")
    print(f"Saved held-out {args.objective} metrics to {args.output}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "fit"):
        command = commands.add_parser(name)
        command.add_argument("--labels", type=Path, required=True)
        command.add_argument("--seed", type=int, default=17)
    command.add_argument("--features", type=Path, required=True)
    command.add_argument("--schema-embeddings", type=Path, help="cached MiniLM schema embeddings for the CLEF head")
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
    command.add_argument("--head", choices=("clef", "linear"), default="clef",
                         help="linear is a diagnosis baseline using mean-pooled MRI tokens")
    command.add_argument("--objective", choices=("joint", "diagnosis"),
                         help="defaults to joint for CLEF and diagnosis for linear")
    command.add_argument("--diagnosis-weighting", choices=("none", "balanced"), default="none",
                         help="balanced uses inverse class frequencies from the training split only")
    command.add_argument("--select-by", choices=("validation-loss", *CHECKPOINT_METRICS), default="validation-loss")
    command.add_argument("--allow-missing-features", action="store_true")
    command.add_argument("--allow-unverified-features", action="store_true", help="explicit synthetic/legacy cache override")
    args = parser.parse_args()
    try:
        scans = read_scans(args.labels)
        splits = split_scans(scans, args.seed)
        if args.command == "inspect":
            print(json.dumps({"cohort": cohort_counts(scans), **{name: cohort_counts(s) for name, s in splits.items()}}, indent=2))
        else:
            args.objective = args.objective or ("diagnosis" if args.head == "linear" else "joint")
            if args.head == "linear" and args.objective != "diagnosis":
                raise ValueError("the linear head supports only --objective diagnosis")
            if args.head == "clef" and args.schema_embeddings is None:
                raise ValueError("the CLEF head requires --schema-embeddings")
            if min(args.epochs, args.batch_size) < 1 or not 0 < args.learning_rate < float("inf"):
                raise ValueError("epochs, batch size and learning rate must be positive and finite")
            if not 0 <= args.dropout < 1 or not 0 <= args.weight_decay < float("inf"):
                raise ValueError("invalid dropout or weight decay")
            fit(args, splits)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")

if __name__ == "__main__":
    main()
