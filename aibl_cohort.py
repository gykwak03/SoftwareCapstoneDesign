"""Read typed AIBL labels and split all visits of a participant together."""
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from scripts.schema import AIBL_VERSION, QUESTION_IDS, aibl_questions, options, schema_hash, validate_record

SCHEMA = AIBL_VERSION
IMAGE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")
CANONICAL = aibl_questions()
OPTION_IDS = {key: tuple(dict(options(q))) for key, q in CANONICAL.items()}

@dataclass(frozen=True)
class Scan:
    image_id: str
    group: str
    labels: tuple

    @property
    def diagnosis(self):
        return self.labels[1]

def parse_scan(row):
    if row["schema_version"] != SCHEMA:
        raise ValueError(f"expected {SCHEMA}; regenerate labels with scripts/aibl_mapping.py")
    validate_record(row)
    if schema_hash(row["request"]["questions"]) != schema_hash(CANONICAL):
        raise ValueError("AIBL question semantics or ordered score criteria differ from the training schema")
    meta = row["metadata"]
    image_id, subject, group = meta["image_id"], meta["subject_id"], meta["split_group"]
    if not isinstance(image_id, str) or not IMAGE_ID.fullmatch(image_id) or row["id"] != f"AIBL:{image_id}":
        raise ValueError("invalid AIBL image ID")
    if not isinstance(subject, str) or not subject or group != f"AIBL:{subject}":
        raise ValueError("split_group must match the AIBL participant ID")
    values = [row["targets"][key]["value"] for key in QUESTION_IDS]
    condition, diagnosis = values[:2]
    if condition is not None and diagnosis is not None and condition != (diagnosis != "CN"):
        raise ValueError("inconsistent clinical condition and diagnosis")
    labels = []
    for key, value in zip(QUESTION_IDS, values):
        if value is None:
            labels.append(-1)
        else:
            identifier = str(value).lower() if type(value) is bool else str(value)
            labels.append(OPTION_IDS[key].index(identifier))
    return Scan(image_id, group, tuple(labels))

def read_scans(path):
    scans, seen = [], set()
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                scan = parse_scan(json.loads(line))
                if scan.image_id in seen:
                    raise ValueError("duplicate image ID")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            scans.append(scan)
            seen.add(scan.image_id)
    if not scans:
        raise ValueError("no AIBL records")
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

def cohort_counts(scans):
    return {"scans": len(scans), "participants": len({s.group for s in scans}),
            "questions": {key: {"observed": sum(s.labels[i] >= 0 for s in scans),
                                "support": dict(Counter(OPTION_IDS[key][s.labels[i]] for s in scans if s.labels[i] >= 0))}
                          for i, key in enumerate(QUESTION_IDS)}}
