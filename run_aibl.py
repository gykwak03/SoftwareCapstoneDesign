"""Inspect AIBL v12 or fit and evaluate a decision head with frozen Brain FM tokens."""

import argparse
import copy
import json
from pathlib import Path

from aibl_cohort import cohort_counts, read_scans, split_scans


def validation_loss(outputs, diagnosis, cdr):
    from aibl_metrics import losses_by_branch, negative_log_likelihood

    losses = [
        negative_log_likelihood(values, labels)
        for values, labels in losses_by_branch(outputs, diagnosis, cdr)
        if len(labels)
    ]
    return sum(losses) / len(losses)


def collect(model, loader, device):
    import numpy as np
    import torch

    logits = [[], [], []]
    diagnosis_labels = []
    cdr_labels = []
    model.eval()
    with torch.inference_mode():
        for tokens, mask, diagnosis, cdr in loader:
            for chunks, output in zip(logits, model(tokens.to(device), mask.to(device))):
                chunks.append(output.cpu().numpy())
            diagnosis_labels.append(diagnosis.numpy())
            cdr_labels.append(cdr.numpy())
    return [np.concatenate(chunks) for chunks in logits], np.concatenate(diagnosis_labels), np.concatenate(cdr_labels)


def select_features(splits, feature_dir, allow_missing):
    selected = {}
    missing = {}
    for name, scans in splits.items():
        labeled = [scan for scan in scans if scan.diagnosis >= 0]
        selected[name] = [scan for scan in labeled if (feature_dir / f"{scan.image_id}.npy").is_file()]
        missing[name] = len(labeled) - len(selected[name])
    if any(missing.values()) and not allow_missing:
        raise ValueError(f"missing labeled MRI token files by split: {missing}; check --features")
    if any(not scans for scans in selected.values()):
        raise ValueError("each participant split must contain labeled MRI tokens")
    if {scan.diagnosis for scan in selected["train"]} != {0, 1, 2}:
        raise ValueError("training requires normal, MCI, and AD MRI tokens")
    train_cdr_groups = {scan.diagnosis for scan in selected["train"] if scan.cdr >= 0}
    if train_cdr_groups != {1, 2}:
        raise ValueError("training requires observed CDR labels for both MCI and AD")
    return selected, missing


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fit(args, splits):
    if not args.features.is_dir():
        raise ValueError(f"token directory does not exist: {args.features}")
    if args.output.exists():
        raise ValueError(f"output already exists; use a new directory: {args.output}")
    usable, missing = select_features(splits, args.features, args.allow_missing_features)

    import torch
    from torch.utils.data import DataLoader

    from aibl_metrics import evaluate, fit_temperatures
    from decision_head import DecisionHead, TokenDataset, collate, decision_loss

    torch.manual_seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    training = TokenDataset(usable["train"], args.features)
    loaders = {
        name: DataLoader(
            training if name == "train" else TokenDataset(scans, args.features, training.width),
            batch_size=args.batch_size,
            shuffle=name == "train",
            collate_fn=collate,
        )
        for name, scans in usable.items()
    }
    model = DecisionHead(training.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_loss = float("inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for tokens, mask, diagnosis, cdr in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            output = model(tokens.to(device), mask.to(device))
            loss = decision_loss(output, diagnosis.to(device), cdr.to(device))
            loss.backward()
            optimizer.step()
        score = validation_loss(*collect(model, loaders["validation"], device))
        print(f"epoch {epoch:02d} validation loss {score:.4f}", flush=True)
        if score < best_loss:
            best_loss, best_state, best_epoch = score, copy.deepcopy(model.state_dict()), epoch

    if best_state is None:
        raise ValueError("training did not produce a finite validation loss")
    model.load_state_dict(best_state)
    temperatures = fit_temperatures(*collect(model, loaders["validation"], device))
    test = collect(model, loaders["test"], device)
    report = {
        "model_id": args.model_id,
        "label_schema": "aibl-three-stage-v12",
        "seed": args.seed,
        "best_epoch": best_epoch,
        "validation_loss": best_loss,
        "temperatures": dict(zip(("condition", "subtype", "cdr"), temperatures)),
        "missing_labeled_features": missing,
        "splits": {name: cohort_counts(scans) for name, scans in usable.items()},
        "test_raw": evaluate(*test, [1.0] * 3),
        "test_calibrated": evaluate(*test, temperatures),
    }
    args.output.mkdir(parents=True)
    write_json(args.output / "metrics.json", report)
    write_json(args.output / "split_ids.json", {
        name: [scan.image_id for scan in scans] for name, scans in usable.items()
    })
    torch.save({
        "model_id": args.model_id, "input_width": training.width,
        "state_dict": model.cpu().state_dict(), "temperatures": temperatures,
    }, args.output / "decision_head.pt")
    print(f"Saved held-out test metrics to {args.output / 'metrics.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "fit"):
        command = commands.add_parser(name)
        command.add_argument("--labels", type=Path, required=True)
        command.add_argument("--seed", type=int, default=17)
    command.add_argument("--features", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--model-id", required=True, help="Brain FM checkpoint or feature extractor identifier")
    command.add_argument("--epochs", type=int, default=25)
    command.add_argument("--batch-size", type=int, default=16)
    command.add_argument("--learning-rate", type=float, default=1e-3)
    command.add_argument("--device", default="auto")
    command.add_argument("--allow-missing-features", action="store_true")
    args = parser.parse_args()
    try:
        scans = read_scans(args.labels)
        splits = split_scans(scans, args.seed)
        if args.command == "inspect":
            print(json.dumps({"cohort": cohort_counts(scans), **{
                name: cohort_counts(rows) for name, rows in splits.items()
            }}, indent=2))
        else:
            if min(args.epochs, args.batch_size) < 1 or not 0 < args.learning_rate < float("inf"):
                raise ValueError("epochs, batch size, and learning rate must be positive and finite")
            fit(args, splits)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
