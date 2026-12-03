"""Summarize MRI cohort diagnosis across seeds and optionally plot loss histories."""
import argparse
import json
from pathlib import Path
from statistics import fmean, stdev


def run_configuration(report):
    training = report["training"]
    outcomes = {"selected_validation_value", "diagnosis_weights", "warmup_steps", "epochs_completed", "stopped_early"}
    return (report.get("cohort", "AIBL"), report["labels_sha256"], report.get("schema_cache_sha256"),
            report["encoder"], report["head_config"],
            {key: value for key, value in training.items() if key not in outcomes})


def summarize(reports):
    configuration = run_configuration(reports[0])
    if any(run_configuration(report) != configuration for report in reports[1:]):
        raise ValueError("summarize runs with the same labels, token cache, head and training settings")

    runs = []
    for report in reports:
        diagnosis = report["test_calibrated"]["questions"]["diagnosis"]
        runs.append({"split_seed": report["seed"], "train_seed": report.get("train_seed", report["seed"]),
                     "best_epoch": report["best_epoch"], "accuracy": diagnosis["accuracy"],
                     "balanced_accuracy": diagnosis["balanced_accuracy"], "macro_f1": diagnosis["macro_f1"],
                     **{f"{label.lower()}_recall": recall for label, recall in diagnosis["recall_by_class"].items()}})
    if len({(item["split_seed"], item["train_seed"]) for item in runs}) != len(runs):
        raise ValueError("duplicate split and training seed pair")

    summary = {}
    recall_keys = [key for key in runs[0] if key.endswith("_recall")]
    for metric in ("accuracy", "balanced_accuracy", "macro_f1", *recall_keys):
        values = [row[metric] for row in runs if row[metric] is not None]
        summary[metric] = {"n": len(values), "mean": fmean(values) if values else None,
                           "sample_std": stdev(values) if len(values) > 1 else None}
    return {"runs": runs, "held_out_diagnosis": summary}


def plot_losses(reports, output):
    if output.exists():
        raise ValueError("loss plot already exists; choose a new output file")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    has_train_loss = any("train_loss" in item for report in reports for item in report["history"])
    panels = [("validation_loss", "Validation loss")]
    if has_train_loss:
        panels.insert(0, ("train_loss", "Training objective loss"))
    figure, axes = plt.subplots(len(panels), 1, figsize=(9, 2.8 * len(panels) + 1), sharex=True,
                                squeeze=False, layout="constrained")
    figure.suptitle(f'{reports[0].get("cohort", "AIBL")} loss by epoch', weight="bold")
    for axis, (key, label) in zip(axes[:, 0], panels):
        for report in reports:
            history = [item for item in report["history"] if key in item]
            if not history:
                continue
            legend = f'Split {report["seed"]} / train {report.get("train_seed", report["seed"])}'
            line, = axis.plot([item["epoch"] for item in history], [item[key] for item in history], label=legend)
            selected = next(item for item in history if item["epoch"] == report["best_epoch"])
            axis.scatter(selected["epoch"], selected[key], color=line.get_color(), edgecolor="white", zorder=3)
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=.25)
    axes[0, 0].legend(frameon=False, fontsize="small", ncols=min(3, len(reports)))
    axes[-1, 0].set_xlabel("Epoch · markers show selected checkpoints")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", type=Path, help="metrics.json from each comparable run")
    parser.add_argument("--plot", type=Path, help="save a loss plot to this path (requires matplotlib)")
    args = parser.parse_args()
    try:
        reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.metrics]
        result = summarize(reports)
        if args.plot is not None:
            plot_losses(reports, args.plot)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ImportError, KeyError, OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
