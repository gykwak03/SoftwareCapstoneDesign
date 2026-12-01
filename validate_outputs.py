"""Read every generated JSONL record and reconcile schema, counts and checksums."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from aibl_cohort import parse_scan
from scripts.schema import validate_record

def validate(path):
    expected = json.loads(path.with_suffix(".summary.json").read_text(encoding="utf-8"))
    seen, subjects, observed, digest = set(), set(), Counter(), hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        for count, line in enumerate(stream, 1):
            digest.update(line)
            try:
                row = json.loads(line)
                validate_record(row)
                if row["id"] in seen:
                    raise ValueError("duplicate record ID")
                seen.add(row["id"])
                subjects.add(row["metadata"]["split_group"])
                if set(row["request"]) != {"state", "questions"}:
                    raise ValueError("unexpected model-input fields")
                if expected["cohort"] == "AIBL":
                    parse_scan(row)
                if expected["cohort"] == "FOMO300K" and len(row["request"]["questions"]["diagnosis"]["criteria"]) != 5:
                    raise ValueError("FOMO requires five diagnostic options")
                observed.update(key for key, value in row["targets"].items() if value["observed"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path.name}:{count}: {error}") from error
    actual = {"records": count, "subjects_within_cohort": len(subjects),
              "observed_targets": dict(observed), "sha256": digest.hexdigest()}
    if any(expected[key] != value for key, value in actual.items()):
        raise ValueError(f"{path.name}: summary/checksum mismatch")
    return {"cohort": expected["cohort"], **actual}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    files = sorted(args.directory.glob("*.jsonl"))
    if not files:
        parser.error("no JSONL files")
    for file in files:
        print(json.dumps(validate(file)), flush=True)

if __name__ == "__main__":
    main()
