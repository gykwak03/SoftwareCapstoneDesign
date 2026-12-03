"""Train and evaluate AIBL or PPMI decision heads on frozen Neuro-JEPA tokens."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time
from aibl_cohort import AIBL_SPEC, COHORTS, cohort_counts, load_cohort_spec, read_scans, split_scans

DIAGNOSIS_ONLY = ("diagnosis",)
CHECKPOINT_METRICS = {"diagnosis-macro-f1": "macro_f1", "diagnosis-balanced-accuracy": "balanced_accuracy"}
STANDARD_DEFAULTS = dict(batch_size=4, learning_rate=1e-4, weight_decay=.01, width=1024, routing_layers=2,
                         layers=4, heads=16, feedforward=4096, dropout=0., diagnosis_weighting="none",
                         select_by="validation-loss", lr_schedule="constant", patience=0)
COMPACT_DEFAULTS = dict(batch_size=16, learning_rate=5e-5, weight_decay=.05, width=384, routing_layers=1,
                        layers=1, heads=6, feedforward=1536, dropout=.2, diagnosis_weighting="balanced",
                        select_by="diagnosis-balanced-accuracy", lr_schedule="warmup-cosine", patience=6)

def set_fit_defaults(args):
    if args.preset == "compact" and args.head != "clef":
        raise ValueError("--preset compact requires the CLEF head")
    defaults = COMPACT_DEFAULTS if args.preset == "compact" else STANDARD_DEFAULTS
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.warmup_ratio is None:
        args.warmup_ratio = .1 if args.lr_schedule == "warmup-cosine" else 0.
    args.objective = args.objective or ("diagnosis" if args.head == "linear" else "joint")

def cosine_lr_factor(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1., (step - warmup_steps) / max(1, total_steps - warmup_steps - 1))
    return .1 + .9 * (1. + math.cos(math.pi * progress)) / 2.

def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def select_features(splits, feature_dir, allow_missing, question_ids, spec=AIBL_SPEC):
    selected, missing = {}, {}
    indices = [spec.question_ids.index(key) for key in question_ids]
    for name, scans in splits.items():
        labeled = [s for s in scans if any(s.labels[i] >= 0 for i in indices)]
        selected[name] = [s for s in labeled if (feature_dir / f"{s.image_id}.npy").is_file()]
        missing[name] = len(labeled) - len(selected[name])
    if any(missing.values()) and not allow_missing:
        raise ValueError(f"missing labeled MRI tokens by split: {missing}")
    if any(not scans for scans in selected.values()):
        raise ValueError("all three participant splits require labeled tokens")
    diagnosis_names = spec.option_ids["diagnosis"]
    if {s.diagnosis for s in selected["train"] if s.diagnosis >= 0} != set(range(len(diagnosis_names))):
        raise ValueError(f"training requires each diagnosis class: {', '.join(diagnosis_names)}")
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

def fit(args, splits, spec=AIBL_SPEC):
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
    question_ids = DIAGNOSIS_ONLY if args.objective == "diagnosis" else spec.question_ids
    usable, missing = select_features(splits, args.features, args.allow_missing_features, question_ids, spec)
    diagnosis_names = spec.option_ids["diagnosis"]
    diagnosis_counts = cohort_counts(usable["train"], spec)["questions"]["diagnosis"]["support"]
    if args.select_by in CHECKPOINT_METRICS:
        validation_classes = {scan.diagnosis for scan in usable["validation"] if scan.diagnosis >= 0}
        if len(validation_classes) != len(diagnosis_names):
            raise ValueError(f"{args.select_by} requires {', '.join(diagnosis_names)} in validation; use --select-by validation-loss")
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
    train_seed = args.seed if args.train_seed is None else args.train_seed
    torch.manual_seed(train_seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    linear = args.head == "linear"
    schema = None if linear else load_schema(args.schema_embeddings, spec.questions)
    training = TokenDataset(usable["train"], args.features, pool_tokens=linear)
    generator = torch.Generator().manual_seed(train_seed) if args.train_seed is not None else None
    loaders = {name: DataLoader(training if name == "train" else TokenDataset(scans, args.features, training.width, linear),
                                batch_size=args.batch_size, shuffle=name == "train", collate_fn=collate,
                                generator=generator if name == "train" else None)
               for name, scans in usable.items()}
    if linear:
        model = AIBLLinearDiagnosisModel(training.width, len(diagnosis_names))
        head_config = model.config
        head_format = f"{spec.name.lower()}-linear-diagnosis-v1"
        head_name = "mean-pooled linear diagnosis head"
    else:
        model = AIBLDecisionModel(training.width, schema, width=args.width, routing_layers=args.routing_layers,
                                  layers=args.layers, heads=args.heads, feedforward=args.feedforward, dropout=args.dropout)
        head_config = model.head.config
        head_format = f"{spec.name.lower()}-joint-schema-head-v1"
        head_name = "MRI-adapted CLEF JointSchemaHead"
    model.to(device)
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    weights = None
    weight_by_class = None
    if args.diagnosis_weighting == "balanced":
        mean_count = sum(diagnosis_counts.values()) / len(diagnosis_names)
        weight_by_class = {name: mean_count / diagnosis_counts[name] for name in diagnosis_names}
        weights = torch.tensor(list(weight_by_class.values()), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(loaders["train"])
    warmup_steps = min(total_steps - 1, int(total_steps * args.warmup_ratio))
    scheduler = (torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: cosine_lr_factor(step, total_steps, warmup_steps))
                 if args.lr_schedule == "warmup-cosine" else None)
    best, best_state, history = (float("inf"), float("inf")), None, []
    checkpoint_metric = CHECKPOINT_METRICS.get(args.select_by)
    logged_classes = ("MCI",) if spec.name == "AIBL" else diagnosis_names
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    print(f"Training {head_name} ({trainable_parameters:,} parameters), split seed {args.seed}, train seed {train_seed}",
          flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = torch.zeros((), device=device)
        starting_lr = optimizer.param_groups[0]["lr"]
        for tokens, mask, labels in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(tokens.to(device), mask.to(device), shuffle_choice_options=True)
            loss = decision_loss(outputs, labels.to(device), question_ids, weights, spec.question_ids)
            if not torch.isfinite(loss):
                raise ValueError("non-finite training loss")
            train_loss_sum += len(labels) * loss.detach()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            ending_lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        train_loss = train_loss_sum.item() / len(training)
        validation, labels, _ = collect(model, loaders["validation"], device, question_ids)
        loss = validation_loss(validation, labels, question_ids, spec.question_ids)
        if not math.isfinite(loss):
            raise ValueError(f"non-finite validation loss at epoch {epoch}")
        diagnosis = evaluate(validation, labels, question_ids=DIAGNOSIS_ONLY, spec=spec)["questions"]["diagnosis"]
        selection_value = diagnosis[checkpoint_metric] if checkpoint_metric else loss
        score = (-selection_value, diagnosis["negative_log_likelihood"]) if checkpoint_metric else (loss, 0.)
        recalls = {label: diagnosis["recall_by_class"][label] for label in logged_classes}
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": loss,
                        "learning_rate_start": starting_lr, "learning_rate_end": ending_lr,
                        "selection_value": selection_value,
                        "diagnosis_macro_f1": diagnosis["macro_f1"], "diagnosis_balanced_accuracy": diagnosis["balanced_accuracy"],
                        **{f"{label.lower()}_recall": recall for label, recall in recalls.items()}})
        progress = f"epoch {epoch:03d} train loss {train_loss:.5f} | validation loss {loss:.5f} | lr {ending_lr:.2e}"
        if checkpoint_metric:
            progress += f" | {args.select_by}={selection_value:.5f}"
        for label, recall in recalls.items():
            if recall is not None:
                progress += f" | {label} recall={recall:.1%}"
        print(progress, flush=True)
        if score < best:
            best, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
        if args.patience and epoch < args.epochs and epoch - best_epoch >= args.patience:
            print(f"Early stop at epoch {epoch}; restoring epoch {best_epoch} ({args.select_by})", flush=True)
            break
    if best_state is None:
        raise ValueError("no finite validation checkpoint")
    model.load_state_dict(best_state)
    validation, labels, _ = collect(model, loaders["validation"], device, question_ids)
    temperatures = fit_temperatures(validation, labels, question_ids, spec.question_ids)
    logits, labels, seconds = collect(model, loaders["test"], device, question_ids)
    model_name = ("Neuro-JEPA" if provenance["encoder_kind"] == "neuro-jepa" else "Unverified encoder features")
    recipe = {"head": args.head, "preset": args.preset, "objective": args.objective,
              "trained_questions": list(question_ids), "trainable_parameters": trainable_parameters,
              "diagnosis_weighting": args.diagnosis_weighting, "diagnosis_weights": weight_by_class,
              "select_by": args.select_by, "selected_validation_value": history[best_epoch - 1]["selection_value"],
              "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
              "weight_decay": args.weight_decay, "lr_schedule": args.lr_schedule, "warmup_ratio": args.warmup_ratio,
              "warmup_steps": warmup_steps, "patience": args.patience, "epochs_completed": len(history),
              "stopped_early": len(history) < args.epochs}
    report = {"model": model_name + " + " + head_name, "cohort": spec.name, "head_config": head_config, "training": recipe,
              "label_schema": spec.label_schema, "seed": args.seed, "train_seed": train_seed, "best_epoch": best_epoch,
              "labels_sha256": file_hash(args.labels),
              "schema_cache_sha256": file_hash(args.schema_embeddings) if schema is not None else None,
              "text_encoder": {k: schema[k] for k in ("model_id", "revision", "schema_hash")} if schema is not None else None,
              "encoder": {k: v for k, v in provenance.items() if k != "images"}, "missing_labeled_features": missing,
              "splits": {name: cohort_counts(scans, spec) for name, scans in usable.items()},
              "temperatures": temperatures, "test_raw": evaluate(logits, labels, question_ids=question_ids, spec=spec),
              "test_calibrated": evaluate(logits, labels, temperatures, question_ids, spec), "history": history,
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
                "label_schema": spec.label_schema}, args.output / "decision_head.pt")
    print(f"Saved held-out {args.objective} metrics to {args.output}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "fit"):
        command = commands.add_parser(name)
        command.add_argument("--labels", type=Path, required=True)
        command.add_argument("--cohort", choices=COHORTS, default="AIBL")
        command.add_argument("--seed", type=int, default=17, help="participant split seed")
    command.add_argument("--features", type=Path, required=True)
    command.add_argument("--schema-embeddings", type=Path, help="cached MiniLM schema embeddings for the CLEF head")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--epochs", type=int, default=25)
    command.add_argument("--train-seed", type=int, help="seed for initialization and batches; defaults to the split seed")
    command.add_argument("--preset", choices=("standard", "compact"), default="standard",
                         help="compact sets the regularized 384-wide CLEF head; explicit flags override it")
    command.add_argument("--batch-size", type=int)
    command.add_argument("--learning-rate", type=float)
    command.add_argument("--weight-decay", type=float)
    command.add_argument("--device", default="auto")
    command.add_argument("--width", type=int)
    command.add_argument("--routing-layers", type=int)
    command.add_argument("--layers", type=int)
    command.add_argument("--heads", type=int)
    command.add_argument("--feedforward", type=int)
    command.add_argument("--dropout", type=float)
    command.add_argument("--lr-schedule", choices=("constant", "warmup-cosine"),
                         help="warmup-cosine decays to 10%% of the peak learning rate")
    command.add_argument("--warmup-ratio", type=float, help="fraction of optimizer updates used for warmup")
    command.add_argument("--patience", type=int, help="early stop after this many epochs without improvement; 0 disables it")
    command.add_argument("--head", choices=("clef", "linear"), default="clef",
                         help="linear is a diagnosis baseline using mean-pooled MRI tokens")
    command.add_argument("--objective", choices=("joint", "diagnosis"),
                         help="defaults to joint for CLEF and diagnosis for linear")
    command.add_argument("--diagnosis-weighting", choices=("none", "balanced"),
                         help="balanced uses inverse class frequencies from the training split only")
    command.add_argument("--select-by", choices=("validation-loss", *CHECKPOINT_METRICS))
    command.add_argument("--allow-missing-features", action="store_true")
    command.add_argument("--allow-unverified-features", action="store_true", help="explicit synthetic/legacy cache override")
    args = parser.parse_args()
    try:
        spec = load_cohort_spec(args.cohort, args.labels)
        scans = read_scans(args.labels, spec)
        splits = split_scans(scans, args.seed)
        if args.command == "inspect":
            print(json.dumps({"cohort": cohort_counts(scans, spec),
                              **{name: cohort_counts(s, spec) for name, s in splits.items()}}, indent=2))
        else:
            set_fit_defaults(args)
            if args.head == "linear" and args.objective != "diagnosis":
                raise ValueError("the linear head supports only --objective diagnosis")
            if args.head == "clef" and args.schema_embeddings is None:
                raise ValueError("the CLEF head requires --schema-embeddings")
            if min(args.epochs, args.batch_size) < 1 or not 0 < args.learning_rate < float("inf"):
                raise ValueError("epochs, batch size and learning rate must be positive and finite")
            if not 0 <= args.dropout < 1 or not 0 <= args.weight_decay < float("inf"):
                raise ValueError("invalid dropout or weight decay")
            if args.patience < 0 or not 0 <= args.warmup_ratio < 1:
                raise ValueError("patience must be nonnegative and warmup ratio must be in [0, 1)")
            if args.lr_schedule == "constant" and args.warmup_ratio:
                raise ValueError("a positive warmup ratio requires --lr-schedule warmup-cosine")
            fit(args, splits, spec)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")

if __name__ == "__main__":
    main()
