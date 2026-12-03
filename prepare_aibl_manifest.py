"""Match MRI NIfTI files or single-series DICOM folders by Image Data ID."""
import argparse
import csv
from pathlib import Path
import re
from aibl_cohort import COHORTS, load_cohort_spec, read_scans

def discover(image_root, wanted):
    found = {identifier: set() for identifier in wanted}
    for path in image_root.rglob("*"):
        if not path.is_file():
            continue
        name = path.name.lower()
        is_nifti = name.endswith((".nii", ".nii.gz"))
        if not is_nifti and path.suffix.lower() not in {".dcm", ".ima"}:
            continue
        identifiers = set(re.findall(r"(?<![A-Za-z0-9])I\d+(?!\d)", str(path.relative_to(image_root)))) & wanted
        if len(identifiers) != 1:
            continue
        identifier = identifiers.pop()
        found[identifier].add(path.resolve() if is_nifti else path.parent.resolve())
    return found

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--cohort", choices=COHORTS, default="AIBL")
    parser.add_argument("--image-root", type=Path, required=True, help="root of the selected T1 MRI series")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()
    if not args.image_root.is_dir():
        parser.error(f"MRI image directory does not exist: {args.image_root}")
    try:
        spec = load_cohort_spec(args.cohort, args.labels)
        scans = read_scans(args.labels, spec)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    found = discover(args.image_root, {s.image_id for s in scans})
    missing = [key for key, paths in found.items() if not paths]
    ambiguous = [key for key, paths in found.items() if len(paths) > 1]
    if ambiguous or (missing and not args.allow_missing):
        parser.error(f"missing {len(missing)}, ambiguous {len(ambiguous)} image IDs; provide an explicit series manifest")
    if not any(found.values()):
        parser.error("no MRI series matched")
    matches = {key: next(iter(paths)) for key, paths in found.items() if paths}
    if len(matches) != len(set(matches.values())):
        parser.error("multiple image IDs resolve to the same MRI file or series folder")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "path"])
        writer.writerows(sorted(matches.items()))
    print(f"Matched {len(found) - len(missing)} image IDs; missing {len(missing)}")

if __name__ == "__main__":
    main()
