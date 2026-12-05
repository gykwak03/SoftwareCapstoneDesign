"""Read typed MRI labels and split all visits of a participant together."""
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property
from scripts.schema import AIBL_VERSION, aibl_questions, options, schema_hash, validate_record

SCHEMA = AIBL_VERSION
IMAGE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")
CANONICAL = aibl_questions()
COHORTS = ("AIBL", "PPMI")
FIXED_SCHEMA_CONTROLS = {
    "ADNI": "CN",
    "CANDI": "Normal",
    "CCNMD": "non_schizophrenia",
    "COBRE": "Control",
    "NUSDAST": "non_schizophrenia",
}
COHORTS += tuple(FIXED_SCHEMA_CONTROLS)


@dataclass(frozen=True)
class CohortSpec:
    name: str
    label_schema: str
    questions: dict
    control_diagnosis: str = "CN"

    @cached_property
    def question_ids(self):
        return tuple(self.questions)

    @cached_property
    def option_ids(self):
        return {key: tuple(dict(options(q))) for key, q in self.questions.items()}

    @cached_property
    def question_hash(self):
        return schema_hash(self.questions)


AIBL_SPEC = CohortSpec("AIBL", SCHEMA, CANONICAL)
OPTION_IDS = AIBL_SPEC.option_ids


def load_cohort_spec(cohort, labels=None):
    if cohort == "AIBL":
        return AIBL_SPEC
    if cohort not in COHORTS or labels is None:
        raise ValueError(f"{cohort} requires a supported cohort and its typed labels JSONL")

    with labels.open(encoding="utf-8-sig") as stream:
        first_line = next((line for line in stream if line.strip()), "")
    try:
        row = json.loads(first_line)
        questions = row["request"]["questions"]
        if cohort in FIXED_SCHEMA_CONTROLS:
            if (row["schema_version"] not in {"cohort-typed-questions-v1", "cohort-clinical-diagnosis-v3"}
                    or not row["id"].startswith(f"{cohort}:")):
                raise ValueError("expected a supported typed label version and cohort ID")
            if questions["condition_present"]["type"] != "noul" or questions["diagnosis"]["type"] != "choice":
                raise ValueError("expected binary condition and categorical diagnosis questions")
            choices = questions["diagnosis"]["criteria"]
            control = FIXED_SCHEMA_CONTROLS[cohort]
            if control not in choices or len(choices) < 2:
                raise ValueError("expected the control and at least one clinical diagnosis")
            diagnosis_order = [control, *sorted(choices.keys() - {control})]
            diagnosis = {**questions["diagnosis"], "criteria": {key: choices[key] for key in diagnosis_order}}
            auxiliaries = {key: questions[key] for key in sorted(questions.keys() - {"condition_present", "diagnosis"})}
            ordered = {"condition_present": questions["condition_present"], "diagnosis": diagnosis, **auxiliaries}
            return CohortSpec(cohort, row["schema_version"], ordered, control)
        kinds = {"condition_present": "noul", "diagnosis": "choice", "gds15": "score"}
        if (row["schema_version"] != "cohort-typed-questions-v1" or not row["id"].startswith("PPMI:")
                or set(questions) != set(kinds) or any(questions[key]["type"] != kind for key, kind in kinds.items())):
            raise ValueError("expected the PPMI condition, diagnosis and GDS-15 questions")
        questions = {key: questions[key] for key in kinds}
        choices = questions["diagnosis"]["criteria"]
        if set(choices) != {"CN", "PD"} or questions["gds15"]["measure"] != "GDTOTAL":
            raise ValueError("expected PPMI Control, Parkinson's disease and GDTOTAL labels")
        if [key for key, _ in options(questions["gds15"])] != [str(value) for value in range(16)]:
            raise ValueError("expected integer GDS-15 options in the range 0–15")
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{labels}: invalid {cohort} question schema ({error})") from error

    # Diagnosis choices are shuffled per record. Keep predictions and weights in CN, PD order.
    questions["diagnosis"] = {**questions["diagnosis"], "criteria": {key: choices[key] for key in ("CN", "PD")}}
    return CohortSpec("PPMI", row["schema_version"], questions)

@dataclass(frozen=True)
class Scan:
    image_id: str
    group: str
    labels: tuple

    @property
    def diagnosis(self):
        return self.labels[1]

def parse_scan(row, spec=AIBL_SPEC):
    if row["schema_version"] != spec.label_schema:
        raise ValueError(f"expected {spec.label_schema} for {spec.name}")
    validate_record(row)
    if schema_hash(row["request"]["questions"]) != spec.question_hash:
        raise ValueError(f"{spec.name} question semantics or ordered score criteria differ from the training schema")
    meta = row["metadata"]
    image_id, subject, group = meta["image_id"], meta["subject_id"], meta["split_group"]
    if not isinstance(image_id, str) or not IMAGE_ID.fullmatch(image_id) or row["id"] != f"{spec.name}:{image_id}":
        raise ValueError(f"invalid {spec.name} image ID")
    if not isinstance(subject, str) or not subject or group != f"{spec.name}:{subject}":
        raise ValueError(f"split_group must match the {spec.name} participant ID")
    values = [row["targets"][key]["value"] for key in spec.question_ids]
    condition, diagnosis = values[:2]
    if (spec.name in {"AIBL", "PPMI"} and condition is not None and diagnosis is not None
            and condition != (diagnosis != spec.control_diagnosis)):
        raise ValueError("inconsistent clinical condition and diagnosis")
    labels = []
    for key, value in zip(spec.question_ids, values):
        if value is None:
            labels.append(-1)
        elif spec.questions[key].get("value_encoding") == "raw_numeric":
            labels.append(row["targets"][key]["class_index"])
        else:
            identifier = str(value).lower() if type(value) is bool else str(value)
            labels.append(spec.option_ids[key].index(identifier))
    return Scan(image_id, group, tuple(labels))

def read_scans(path, spec=AIBL_SPEC):
    scans, seen = [], set()
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                scan = parse_scan(json.loads(line), spec)
                if scan.image_id in seen:
                    raise ValueError("duplicate image ID")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            scans.append(scan)
            seen.add(scan.image_id)
    if not scans:
        raise ValueError(f"no {spec.name} records")
    return sorted(scans, key=lambda item: item.image_id)

def split_scans(scans, seed):
    grouped = {}
    for scan in scans:
        grouped[scan.group] = max(scan.diagnosis, grouped.get(scan.group, -1))
    strata = defaultdict(list)
    for group, diagnosis in sorted(grouped.items()):
        strata[diagnosis].append(group)
    rng, membership = random.Random(seed), {}
    for diagnosis in sorted(strata):
        groups = strata[diagnosis]
        rng.shuffle(groups)
        holdout = max(1, round(.15 * len(groups))) if len(groups) >= 3 else 0
        for i, group in enumerate(groups):
            membership[group] = "test" if i < holdout else "validation" if i < 2 * holdout else "train"
    result = {name: [] for name in ("train", "validation", "test")}
    for scan in scans:
        result[membership[scan.group]].append(scan)
    return result

def cohort_counts(scans, spec=AIBL_SPEC):
    return {"scans": len(scans), "participants": len({s.group for s in scans}),
            "questions": {key: {"observed": sum(s.labels[i] >= 0 for s in scans),
                                "support": dict(Counter(spec.option_ids[key][s.labels[i]] for s in scans if s.labels[i] >= 0))}
                          for i, key in enumerate(spec.question_ids)}}
