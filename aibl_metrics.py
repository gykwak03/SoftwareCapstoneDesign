"""Validation-only calibration and predicted-branch AIBL evaluation."""

import numpy as np

from aibl_cohort import CDR, DIAGNOSES


def softmax(logits, temperature):
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    exp = np.exp(scaled - scaled.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def negative_log_likelihood(logits, labels, temperature=1.0):
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    return float(np.mean(np.logaddexp.reduce(scaled, axis=1) - scaled[np.arange(len(labels)), labels]))


def losses_by_branch(logits, diagnosis, cdr):
    presence, subtype, severity = logits
    diseased = diagnosis > 0
    observed_cdr = cdr >= 0
    return (
        (presence, diseased.astype(int)),
        (subtype[diseased], diagnosis[diseased] - 1),
        (severity[observed_cdr, diagnosis[observed_cdr] - 1], cdr[observed_cdr]),
    )


def fit_temperatures(logits, diagnosis, cdr):
    candidates = np.unique(np.append(np.geomspace(0.25, 4.0, 49), 1.0))
    result = []
    for values, labels in losses_by_branch(logits, diagnosis, cdr):
        if len(np.unique(labels)) < 2:
            result.append(1.0)
        else:
            result.append(float(min(candidates, key=lambda t: negative_log_likelihood(values, labels, t))))
    return result


def decode(logits, temperatures):
    presence, subtype, severity = (
        softmax(values, temperature) for values, temperature in zip(logits, temperatures)
    )
    condition = presence.argmax(axis=1)
    diagnosis = np.where(condition, subtype.argmax(axis=1) + 1, 0)
    diagnosis_probabilities = np.column_stack((presence[:, 0], presence[:, 1, None] * subtype))
    # Both CDR branches were scored in the same forward pass. Route using the predicted diagnosis.
    chosen = severity[np.arange(len(diagnosis)), np.maximum(diagnosis - 1, 0)]
    cdr = np.where(condition, chosen.argmax(axis=1), -1)
    return presence, condition, diagnosis_probabilities, diagnosis, cdr


def auroc(labels, scores):
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    average_ranks = counts.cumsum() - (counts - 1) / 2
    rank_sum = average_ranks[inverse][labels].sum()
    return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def calibration_error(correct, confidence, bins=10):
    bin_ids = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(sum(
        selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
        for index in range(bins) if (selected := bin_ids == index).any()
    ))


def classification(labels, prediction, probabilities, names):
    support = np.bincount(labels, minlength=len(names))
    matrix = np.zeros((len(names), len(names)), dtype=int)
    np.add.at(matrix, (labels, prediction), 1)
    true_positives = matrix.diagonal()
    denominator = support + matrix.sum(axis=0)
    f1 = (2 * true_positives[support > 0]) / denominator[support > 0]
    areas = [auroc(labels == index, probabilities[:, index]) for index in range(len(names))]
    defined_areas = [value for value in areas if value is not None]
    confidence = probabilities[np.arange(len(labels)), prediction]
    return {
        "n": len(labels),
        "support": dict(zip(names, map(int, support))),
        "accuracy": float(np.mean(labels == prediction)),
        "macro_f1": float(f1.mean()),
        "auroc_ovr": dict(zip(names, areas)),
        "auroc_macro_ovr": float(np.mean(defined_areas)) if defined_areas else None,
        "ece_10_bins": calibration_error(labels == prediction, confidence),
        "brier_multiclass": float(np.mean(np.sum(
            (probabilities - np.eye(len(names))[labels]) ** 2, axis=1
        ))),
        "confusion_matrix": matrix.tolist(),
    }


def evaluate(logits, diagnosis, cdr, temperatures):
    p1, predicted_condition, p2, predicted_diagnosis, predicted_cdr = decode(logits, temperatures)
    cdr_observed = cdr >= 0
    cdr_predicted = cdr_observed & (predicted_cdr >= 0)
    complete = (diagnosis == 0) | cdr_observed
    correct_path = (predicted_diagnosis == diagnosis) & (predicted_cdr == cdr)
    points = np.asarray(CDR, dtype=float)
    return {
        "stage1_condition": classification(
            (diagnosis > 0).astype(int), predicted_condition, p1, ("normal", "condition")
        ),
        "stage2_diagnosis": classification(diagnosis, predicted_diagnosis, p2, DIAGNOSES),
        "stage3_disease_cdr": {
            "n_observed": int(cdr_observed.sum()),
            "n_with_numeric_prediction": int(cdr_predicted.sum()),
            "numeric_coverage": float(cdr_predicted.sum() / cdr_observed.sum()) if cdr_observed.any() else None,
            "exact_accuracy": float(np.mean(predicted_cdr[cdr_observed] == cdr[cdr_observed]))
            if cdr_observed.any() else None,
            "mae_on_numeric_predictions": float(np.mean(
                np.abs(points[predicted_cdr[cdr_predicted]] - points[cdr[cdr_predicted]])
            )) if cdr_predicted.any() else None,
        },
        "fully_observed_path": {
            "n": int(complete.sum()),
            "exact_accuracy": float(correct_path[complete].mean()) if complete.any() else None,
        },
    }
