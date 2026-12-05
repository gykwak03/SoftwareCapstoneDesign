"""Typed cohort-specific schemas. Score order is fixed; choice IDs are semantic."""
import copy
import hashlib
import json
import random

AIBL_VERSION = "aibl-multi-question-v1"
QUESTION_IDS = ("condition_present", "diagnosis", "cdr", "delayed_recall", "mmse")
DIAGNOSES = {"CN": "Cognitively Normal (CN)", "MCI": "Mild Cognitive Impairment (MCI)",
             "AD": "Alzheimer's Disease Dementia (AD)"}

def score(instructions, descriptions, measure, numeric_values=None):
    result = {"type": "score", "instructions": instructions, "criteria": list(descriptions), "measure": measure}
    if numeric_values is not None:
        result["numeric_values"] = list(numeric_values)
    return result

def aibl_questions():
    return {
        "condition_present": {"type": "noul", "instructions":
            "Does this T1w brain MRI belong to a subject with clinical cognitive impairment (MCI or Alzheimer's disease)?"},
        "diagnosis": {"type": "choice", "instructions":
            "Which clinical diagnostic classification corresponds to this scan?", "criteria": dict(DIAGNOSES)},
        "cdr": score("What is the Clinical Dementia Rating (CDR) global severity stage?", [
            "0.0 - Normal / No Dementia", "0.5 - Questionable / Very Mild Impairment",
            "1.0 - Mild Dementia", "2.0+ - Moderate to Severe Dementia"], "CDGLOBAL"),
        "delayed_recall": score("What is the Logical Memory II Delayed Recall (LDELTOTAL) performance tier?", [
            "Intact (>= 10)", "Borderline / Mild Deficit (5 - 9)",
            "Severe Episodic Memory Deficit (0 - 4)"], "LDELTOTAL"),
        "mmse": score("What is the global cognitive tier on the Mini-Mental State Examination (MMSE)?", [
            "Intact (28 - 30)", "Mildly Reduced (24 - 27)", "Moderately Impaired (18 - 23)",
            "Severely Impaired (< 18)"], "MMSCORE"),
    }

def options(question):
    kind = question["type"]
    if kind == "noul":
        return [("true", "Yes / True"), ("false", "No / False")]
    if kind == "choice":
        return list(question["criteria"].items())
    if kind == "score":
        if question.get("value_encoding") == "raw_numeric":
            return [(str(value), text) for value, text in zip(question["numeric_values"], question["criteria"])]
        return [(str(i), text) for i, text in enumerate(question["criteria"])]
    raise ValueError(f"unsupported question type: {kind}")

def target(value, **provenance):
    return {"value": value, "observed": value is not None, **provenance}

def stable_random(seed, identity):
    digest = hashlib.sha256(f"{seed}:{identity}".encode()).digest()
    return random.Random(int.from_bytes(digest[:16], "big"))

def sample_choices(choices, answer, identity, seed=17, distractors=4):
    if answer is not None and answer not in choices:
        raise ValueError("answer is not in the cohort's choice pool")
    rng = stable_random(seed, identity)
    others = sorted(key for key in choices if key != answer)
    count = min(distractors, len(others)) if answer is not None else min(distractors + 1, len(others))
    keys = rng.sample(others, count) + ([answer] if answer is not None else [])
    rng.shuffle(keys)
    return {key: choices[key] for key in keys}

def shuffled_request(questions, identity, seed=17, state=None):
    result = copy.deepcopy(questions)
    rng = stable_random(seed, identity)
    for question in result.values():
        if question["type"] == "choice":
            items = list(question["criteria"].items())
            rng.shuffle(items)
            question["criteria"] = dict(items)
    return {"state": state or {"task": "Evaluate the associated brain scan."}, "questions": result}

def schema_hash(questions):
    return hashlib.sha256(json.dumps(questions, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def validate_record(row):
    questions, targets = row["request"]["questions"], row["targets"]
    if not questions or questions.keys() != targets.keys():
        raise ValueError("question and target IDs must match")
    for key, question in questions.items():
        value = targets[key]["value"]
        if type(targets[key]["observed"]) is not bool or targets[key]["observed"] != (value is not None):
            raise ValueError(f"inconsistent observed flag: {key}")
        allowed = dict(options(question))
        if value is None:
            continue
        if question["type"] == "noul":
            if type(value) is not bool:
                raise ValueError(f"noul target must be boolean: {key}")
        elif question["type"] == "score":
            if question.get("value_encoding") == "raw_numeric":
                values = question["numeric_values"]
                if type(value) not in (int, float) or value not in values:
                    raise ValueError(f"invalid raw score: {key}")
                if targets[key].get("class_index") != values.index(value):
                    raise ValueError(f"inconsistent score class_index: {key}")
            elif type(value) is not int or str(value) not in allowed:
                raise ValueError(f"invalid ordered score index: {key}")
        elif not isinstance(value, str) or value not in allowed:
            raise ValueError(f"invalid choice target: {key}")
