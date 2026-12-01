"""Generate typed question JSONL for every supplied cohort, without GPU inference."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile
from scripts.cohort_generation import COHORTS, iter_cohort
from scripts.schema import validate_record

def generate(cohort, args):
    destination = args.output / f"{cohort}.jsonl"
    if destination.exists() or destination.with_suffix(".summary.json").exists():
        raise ValueError(f"output exists: {destination}")
    count, subjects, observed = 0, set(), Counter()
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=args.output, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for row in iter_cohort(cohort, args.metadata_root, args.seed, args.max_gap_days, args.fomo_images, args.soop_labels):
                validate_record(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                count += 1
                subjects.add(row["metadata"]["split_group"])
                observed.update(key for key, label in row["targets"].items() if label["observed"])
            stream.close()
            if count == 0:
                raise ValueError(f"no records: {cohort}")
            # Publish only a complete file, exclusively, on Windows and POSIX.
            if os.name == "nt":
                temporary.rename(destination)
            else:
                os.link(temporary, destination)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)
    with destination.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    summary = {"cohort": cohort, "records": count, "subjects_within_cohort": len(subjects),
               "observed_targets": dict(observed), "seed": args.seed, "sha256": digest,
               "unit": "image_or_study_inventory" if cohort in COHORTS[:5] else "subject_or_visit_metadata_row",
               "cross_cohort_subject_deduplication": "requires_original_ID_and_image_manifest_review"}
    destination.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohorts", nargs="+", choices=COHORTS, default=list(COHORTS))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-gap-days", type=int, default=90)
    parser.add_argument("--fomo-images", choices=("all", "t1w"), default="all")
    parser.add_argument("--soop-labels", type=Path, help="verified SOOP acute-stroke table, optional")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for cohort in args.cohorts:
        generate(cohort, args)

if __name__ == "__main__":
    main()
