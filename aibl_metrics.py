"""Independent per-question metrics and validation-only temperature scaling."""
import numpy as np
from aibl_cohort import AIBL_SPEC
from scripts.schema import QUESTION_IDS

def softmax(logits, temperature=1.):
    values = np.asarray(logits, dtype=np.float64) / temperature
    exp = np.exp(values - values.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)

def negative_log_likelihood(logits, labels, temperature=1.):
    values = np.asarray(logits, dtype=np.float64) / temperature
    return float(np.mean(np.logaddexp.reduce(values, axis=1) - values[np.arange(len(labels)), labels]))

def validation_loss(logits, labels, question_ids=QUESTION_IDS, label_questions=QUESTION_IDS):
    losses = [negative_log_likelihood(logits[key][mask], labels[mask, i])
              for i, key in enumerate(label_questions)
              if key in question_ids and (mask := labels[:, i] >= 0).any()]
    if not losses:
        raise ValueError("validation set has no observed labels")
    return float(np.mean(losses))

def fit_temperatures(logits, labels, question_ids=QUESTION_IDS, label_questions=QUESTION_IDS):
    candidates = np.unique(np.append(np.geomspace(.25, 4., 49), 1.))
    temperatures = {}
    for key in question_ids:
        i = label_questions.index(key)
        mask = labels[:, i] >= 0
        selected = labels[mask, i]
        temperatures[key] = (float(min(candidates, key=lambda t: negative_log_likelihood(logits[key][mask], selected, t)))
                             if len(np.unique(selected)) >= 2 else 1.)
    return temperatures

def auroc(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if not positives or not negatives:
        return None
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = counts.cumsum() - (counts - 1) / 2
    return float((ranks[inverse][labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))

def calibration_error(correct, confidence, bins=10):
    ids = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(sum(mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
                     for i in range(bins) if (mask := ids == i).any()))

def classification(labels, probabilities, names):
    if not len(labels):
        return {"n": 0, "support": dict.fromkeys(names, 0), "accuracy": None,
                "macro_f1": None, "balanced_accuracy": None, "recall_by_class": dict.fromkeys(names),
                "auroc_ovr": dict.fromkeys(names), "auroc_macro_ovr": None, "ece_10_bins": None}
    prediction = probabilities.argmax(1)
    support = np.bincount(labels, minlength=len(names))
    matrix = np.zeros((len(names), len(names)), dtype=int)
    np.add.at(matrix, (labels, prediction), 1)
    present = support > 0
    denominator = support + matrix.sum(0)
    true_positives = matrix.diagonal()
    f1 = 2 * true_positives[present] / denominator[present]
    recalls = {name: float(tp / count) if count else None for name, tp, count in zip(names, true_positives, support)}
    areas = [auroc(labels == i, probabilities[:, i]) for i in range(len(names))]
    defined = [x for x in areas if x is not None]
    return {"n": len(labels), "support": dict(zip(names, map(int, support))),
            "accuracy": float((labels == prediction).mean()), "macro_f1": float(f1.mean()),
            "balanced_accuracy": float((true_positives[present] / support[present]).mean()), "recall_by_class": recalls,
            "auroc_ovr": dict(zip(names, areas)), "auroc_macro_ovr": float(np.mean(defined)) if defined else None,
            "auroc_defined_classes": len(defined),
            "ece_10_bins": calibration_error(labels == prediction, probabilities.max(1)),
            "brier_multiclass": float(np.mean(np.sum((probabilities - np.eye(len(names))[labels]) ** 2, axis=1))),
            "negative_log_likelihood": float(-np.log(probabilities[np.arange(len(labels)), labels].clip(1e-15)).mean()),
            "confusion_matrix": matrix.tolist()}

def evaluate(logits, labels, temperatures=None, question_ids=None, spec=AIBL_SPEC):
    question_ids = spec.question_ids if question_ids is None else question_ids
    temperatures = temperatures or dict.fromkeys(question_ids, 1.)
    probabilities = {key: softmax(logits[key], temperatures[key]) for key in question_ids}
    questions = {}
    for key in question_ids:
        i = spec.question_ids.index(key)
        mask = labels[:, i] >= 0
        questions[key] = classification(labels[mask, i], probabilities[key][mask], spec.option_ids[key])
        questions[key]["n_missing"] = int((~mask).sum())
        if spec.questions[key]["type"] == "score":
            prediction = probabilities[key][mask].argmax(1)
            questions[key]["ordinal_index_mae"] = float(np.abs(prediction - labels[mask, i]).mean()) if mask.any() else None
    result = {"questions": questions}
    if tuple(question_ids) != spec.question_ids:
        return result
    predictions = np.column_stack([probabilities[key].argmax(1) for key in spec.question_ids])
    complete = (labels >= 0).all(1)
    result["fully_observed_path"] = {"n": int(complete.sum()),
                                     "exact_accuracy": float((predictions[complete] == labels[complete]).all(1).mean()) if complete.any() else None}
    result["condition_diagnosis_inconsistency_rate"] = float(((predictions[:, 0] == 0) != (predictions[:, 1] != 0)).mean())
    return result
