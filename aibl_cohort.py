"""Read AIBL v12 labels and split by participant."""

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

DIAGNOSES = ("normal", "MCI", "AD")
CDR = (0, 0.5, 1, 2, 3)
NOT_APPLICABLE = "해당 없음"
SCHEMA = "aibl-three-stage-v12"
IMAGE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")


@dataclass(frozen=True)
class Scan:
    image_id: str
    group: str
    diagnosis: int
    cdr: int


def read_scans(path):
    scans = []
    seen = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                scan = parse_scan(row)
                if scan.image_id in seen:
                    raise ValueError("duplicate image_id")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            scans.append(scan)
            seen.add(scan.image_id)
    if not scans:
        raise ValueError(f"{path}: no AIBL records")
    return sorted(scans, key=lambda scan: scan.image_id)


def target_value(targets, name):
    target = targets[name]
    value = target["value"]
    if type(target["observed"]) is not bool or target["observed"] != (value is not None):
        raise ValueError(f"inconsistent observed flag in {name}")
    return value


def parse_scan(row):
    if row["schema_version"] != SCHEMA:
        raise ValueError(f"expected {SCHEMA}")
    metadata = row["metadata"]
    image_id = metadata["image_id"]
    subject = metadata["subject_id"]
    group = metadata["split_group"]
    if not IMAGE_ID.fullmatch(image_id) or row["id"] != f"AIBL:{image_id}":
        raise ValueError("invalid AIBL image ID")
    if not isinstance(subject, str) or not subject or group != f"AIBL:{subject}":
        raise ValueError("split_group must match the AIBL participant ID")

    targets = row["targets"]
    condition = target_value(targets, "stage1_condition_present")
    diagnosis = target_value(targets, "stage2_diagnosis")
    severity = target_value(targets, "stage3_severity")
    if condition is None and diagnosis is None and severity is None:
        return Scan(image_id, group, -1, -1)
    if condition is False and diagnosis == severity == NOT_APPLICABLE:
        return Scan(image_id, group, 0, -1)
    if condition is not True or diagnosis not in DIAGNOSES[1:]:
        raise ValueError("inconsistent AIBL condition and diagnosis")
    if severity is not None and (type(severity) is not int or not 0 <= severity < len(CDR)):
        raise ValueError("invalid Global CDR option index")
    return Scan(image_id, group, DIAGNOSES.index(diagnosis), -1 if severity is None else severity)


def split_scans(scans, seed):
    """Use each participant's highest observed group to stratify the split."""
    group_diagnosis = {}
    for scan in scans:
        group_diagnosis[scan.group] = max(scan.diagnosis, group_diagnosis.get(scan.group, -1))
    strata = defaultdict(list)
    for group, diagnosis in sorted(group_diagnosis.items()):
        strata[diagnosis].append(group)

    randomizer = random.Random(seed)
    membership = {}
    for diagnosis in sorted(strata):
        groups = strata[diagnosis]
        randomizer.shuffle(groups)
        holdout = max(1, round(0.15 * len(groups))) if len(groups) >= 3 else 0
        for index, group in enumerate(groups):
            if index < holdout:
                membership[group] = "test"
            elif index < 2 * holdout:
                membership[group] = "validation"
            else:
                membership[group] = "train"
    splits = {name: [] for name in ("train", "validation", "test")}
    for scan in scans:
        splits[membership[scan.group]].append(scan)
    return splits


def cohort_counts(scans):
    labels = Counter(scan.diagnosis for scan in scans)
    return {
        "scans": len(scans),
        "participants": len({scan.group for scan in scans}),
        "diagnosis": {name: labels[index] for index, name in enumerate(DIAGNOSES)},
        "unobserved_diagnosis": labels[-1],
        "observed_disease_cdr": sum(scan.cdr >= 0 for scan in scans),
    }
