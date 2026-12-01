"""Join AIBL diagnosis and three independent assessments to every MRI visit."""
import argparse
import csv
import json
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
if __package__:
    from .schema import AIBL_VERSION, aibl_questions, shuffled_request, target, validate_record
else:
    from schema import AIBL_VERSION, aibl_questions, shuffled_request, target, validate_record

VISITS = {"base": "bl", "18 mo": "m18", "36 mo": "m36", "54 mo": "m54", "72 mo": "m72"}
MAX_CDR_GAP_DAYS = 90

def normalize(value):
    value = (value or "").strip()
    try:
        number = Decimal(value)
        return format(number.normalize(), "f") if number.is_finite() else ""
    except InvalidOperation:
        return value

def read_csv(path, required_columns):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)) or not set(required_columns) <= set(columns):
            raise ValueError(f"{Path(path).name}: missing or duplicate columns")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f"{Path(path).name}: malformed CSV row")
        return rows

def index_visits(rows):
    result = {}
    for row in rows:
        key = normalize(row["RID"]), row["VISCODE"].strip().lower()
        if not all(key) or key in result:
            raise ValueError("missing or duplicate participant/visit key")
        result[key] = row
    return result

def cdr_date_gap_days(acquisition_date, assessment_date):
    try:
        return abs((datetime.strptime(acquisition_date.strip(), "%m/%d/%Y") -
                    datetime.strptime(assessment_date.strip(), "%m/%d/%Y")).days)
    except (ValueError, AttributeError):
        return None

def score_tier(measure, raw):
    try:
        number = Decimal(str(raw).strip())
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    if measure == "CDGLOBAL":
        return {Decimal("0"): 0, Decimal("0.5"): 1, Decimal("1"): 2,
                Decimal("2"): 3, Decimal("3"): 3}.get(number)
    if number != number.to_integral_value():
        return None
    if measure == "MMSCORE" and 0 <= number <= 30:
        return 0 if number >= 28 else 1 if number >= 24 else 2 if number >= 18 else 3
    if measure == "LDELTOTAL" and 0 <= number <= 50:
        return 0 if number >= 10 else 1 if number >= 5 else 2
    return None

def assessment_target(image, row, measure, source, max_gap):
    raw = (row or {}).get(measure, "")
    tier = score_tier(measure, raw)
    gap = cdr_date_gap_days(image.get("Acq Date", ""), (row or {}).get("EXAMDATE", ""))
    reason = "observed"
    if tier is None:
        reason = "missing_or_invalid_score"
    elif gap is None:
        tier, reason = None, "missing_or_invalid_date"
    elif gap > max_gap:
        tier, reason = None, "assessment_outside_time_window"
    return target(tier, raw_score=raw, source_file=source, source_column=measure,
                  date_gap_days=gap, reason=reason)

def compile_aibl(metadata_dir, seed=17, max_gap_days=90):
    if max_gap_days < 0:
        raise ValueError("assessment time window must be nonnegative")
    root = Path(metadata_dir)
    images = read_csv(root / "AIBL_filtered_1_12_2025.csv", ["Image Data ID", "Subject", "Visit", "Acq Date"])
    diagnoses = index_visits(read_csv(root / "aibl_pdxconv_01-Jun-2018.csv", ["RID", "VISCODE", "DXCURREN"]))
    sources = {"cdr": ("aibl_cdr_01-Jun-2018.csv", "CDGLOBAL"),
               "delayed_recall": ("aibl_neurobat_01-Jun-2018.csv", "LDELTOTAL"),
               "mmse": ("aibl_mmse_01-Jun-2018.csv", "MMSCORE")}
    tables = {key: index_visits(read_csv(root / filename, ["RID", "VISCODE", "EXAMDATE", column]))
              for key, (filename, column) in sources.items()}
    records, seen = [], set()
    for image in images:
        image_id = image["Image Data ID"].strip()
        rid = normalize(image["Subject"])
        raw_visit = " ".join(image["Visit"].strip().lower().split())
        visit = VISITS.get(raw_visit, raw_visit)
        if not image_id or image_id in seen or not rid or not visit:
            raise ValueError("missing or duplicate image/participant/visit ID")
        seen.add(image_id)
        key = rid, visit
        raw_dx = normalize(diagnoses.get(key, {}).get("DXCURREN"))
        diagnosis = {"1": "CN", "2": "MCI", "3": "AD"}.get(raw_dx)
        targets = {"condition_present": target(None if diagnosis is None else diagnosis != "CN"),
                   "diagnosis": target(diagnosis)}
        for name, (filename, column) in sources.items():
            targets[name] = assessment_target(image, tables[name].get(key), column, filename, max_gap_days)
        record = {"schema_version": AIBL_VERSION, "id": f"AIBL:{image_id}",
                  "request": shuffled_request(aibl_questions(), image_id, seed), "targets": targets,
                  "metadata": {"cohort": "AIBL", "subject_id": rid, "image_id": image_id,
                               "visit_code": visit, "split_group": f"AIBL:{rid}",
                               "diagnosis_original": raw_dx, "max_assessment_gap_days": max_gap_days,
                               "age": image.get("Age"), "sex": image.get("Sex"),
                               "label_basis": "clinical_record_not_lesion_annotation"}}
        validate_record(record)
        records.append(record)
    return records

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-gap-days", type=int, default=90)
    args = parser.parse_args()
    try:
        records = compile_aibl(args.metadata_dir, args.seed, args.max_gap_days)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"error: {error}\n")
    print(f"Saved {len(records)} AIBL records")

if __name__ == "__main__":
    main()
