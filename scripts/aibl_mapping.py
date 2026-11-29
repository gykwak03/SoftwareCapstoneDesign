"""AIBL의 영상 목록·진단·CDR을 연결해 3단계 질문 JSONL을 만듭니다."""

import argparse
import csv
import json
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

if __package__:
    from .cohort_questions import (AIBL_DIAGNOSES, CDR_LEVELS, NOT_APPLICABLE,
                                  COMMON_QUESTIONS, COMMON_REQUEST, QUESTION_SCHEMA_VERSION)
else:
    from cohort_questions import (AIBL_DIAGNOSES, CDR_LEVELS, NOT_APPLICABLE,
                                 COMMON_QUESTIONS, COMMON_REQUEST, QUESTION_SCHEMA_VERSION)

IMAGE_FILE = "AIBL_filtered_1_12_2025.csv"
DIAGNOSIS_FILE = "aibl_pdxconv_01-Jun-2018.csv"
CDR_FILE = "aibl_cdr_01-Jun-2018.csv"
VISITS = {"base": "bl", "18 mo": "m18", "36 mo": "m36", "54 mo": "m54", "72 mo": "m72"}
MAX_CDR_GAP_DAYS = 90
QUESTIONS = COMMON_QUESTIONS


def normalize(value):
    """빈 값은 빈 문자열로, 3.0 같은 숫자 표기는 3으로 통일합니다."""
    value = (value or "").strip()
    try:
        number = Decimal(value)
        return format(number.normalize(), "f") if number.is_finite() else ""
    except InvalidOperation:
        return value


def read_csv(path, required_columns):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)) or not set(required_columns) <= set(columns):
            raise ValueError(f"{path.name}: 필수 열이 없거나 열 이름이 중복됩니다.")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f"{path.name}: CSV 행의 열 수가 맞지 않습니다.")
        return rows


def index_visits(rows):
    """같은 대상자의 같은 방문을 찾는 사전입니다."""
    result = {}
    for row in rows:
        key = (normalize(row["RID"]), row["VISCODE"].strip().lower())
        if not all(key) or key in result:
            raise ValueError("임상표의 RID·VISCODE가 비어 있거나 중복됩니다.")
        result[key] = row
    return result


def cdr_date_gap_days(acquisition_date, assessment_date):
    """AIBL 날짜 두 개의 절대 차이를 일수로 반환합니다."""
    try:
        acquisition = datetime.strptime(acquisition_date.strip(), "%m/%d/%Y").date()
        assessment = datetime.strptime(assessment_date.strip(), "%m/%d/%Y").date()
    except ValueError:
        return None
    return abs((acquisition - assessment).days)


def compile_aibl(metadata_dir):
    metadata_dir = Path(metadata_dir)

    # 1. 영상 목록을 읽고, 진단과 CDR은 (대상자, 방문)으로 찾습니다.
    images = read_csv(metadata_dir / IMAGE_FILE, ["Image Data ID", "Subject", "Visit"])
    diagnoses = index_visits(read_csv(metadata_dir / DIAGNOSIS_FILE, ["RID", "VISCODE", "DXCURREN"]))
    cdrs = index_visits(read_csv(metadata_dir / CDR_FILE, ["RID", "VISCODE", "CDGLOBAL"]))
    records, seen = [], set()
    for image in images:
        image_id = image["Image Data ID"].strip()
        rid = normalize(image["Subject"])
        visit = " ".join(image["Visit"].strip().lower().split())
        visit = VISITS.get(visit, visit)
        if not image_id or image_id in seen or not rid or not visit:
            raise ValueError("영상 ID가 비어 있거나 중복되었거나, 대상자·방문 정보가 없습니다.")
        seen.add(image_id)
        diagnosis = diagnoses.get((rid, visit), {})
        cdr = cdrs.get((rid, visit), {})
        dx, raw_cdr = normalize(diagnosis.get("DXCURREN")), normalize(cdr.get("CDGLOBAL"))
        # 2. 1단계는 연구용 진단 그룹 구분이며 MRI 병변 판독 결과가 아닙니다.
        condition_present, diagnosis_group, severity_index = None, None, None
        severity_source = "diagnosis_unknown"
        date_gap = None
        if dx == "1":
            condition_present, diagnosis_group, severity_index = False, NOT_APPLICABLE, NOT_APPLICABLE
            severity_source = "normal_not_applicable_rule"
        elif dx == "2":
            condition_present, diagnosis_group = True, "MCI"
            severity_source = "cdr_missing_or_unrecognized"
        elif dx == "3":
            condition_present, diagnosis_group = True, "AD"
            severity_source = "cdr_missing_or_unrecognized"

        # MCI와 AD 모두 선택지 번호 0~4가 CDR 점수 0, 0.5, 1, 2, 3에 대응합니다.
        if dx in ("2", "3"):
            if raw_cdr == "0":
                severity_index = 0
            elif raw_cdr == "0.5":
                severity_index = 1
            elif raw_cdr == "1":
                severity_index = 2
            elif raw_cdr == "2":
                severity_index = 3
            elif raw_cdr == "3":
                severity_index = 4
            if severity_index is not None:
                date_gap = cdr_date_gap_days(image.get("Acq Date", ""), cdr.get("EXAMDATE", ""))
                if date_gap is None:
                    severity_index = None
                    severity_source = "cdr_date_missing_or_invalid"
                elif date_gap > MAX_CDR_GAP_DAYS:
                    severity_index = None
                    severity_source = "cdr_date_gap_exceeds_limit"
                else:
                    severity_source = "CDGLOBAL"

        # 3. 영상 한 건마다 질문과 정답을 저장합니다.
        values = {"stage1_condition_present": condition_present, "stage2_diagnosis": diagnosis_group,
                  "stage3_severity": severity_index}
        records.append({
            "schema_version": "aibl-three-stage-v12",
            "id": f"AIBL:{image_id}",
            "request": COMMON_REQUEST,
            "targets": {key: {"value": value, "observed": value is not None} for key, value in values.items()},
            # 정답과 연결 정보는 모델 입력(request)에 포함하지 않습니다.
            "metadata": {"question_schema_version": QUESTION_SCHEMA_VERSION,
                         "subject_id": rid, "image_id": image_id, "visit_code": visit,
                         "split_group": f"AIBL:{rid}", "DXCURREN": dx, "CDGLOBAL": raw_cdr,
                         "cdr_index_to_value": CDR_LEVELS,
                         "cdr_date_gap_days": date_gap,
                         "diagnosis_group_original": {"1": "normal", "2": "MCI", "3": "AD"}.get(dx),
                         "stage3_value_type": "category" if dx == "1" else "zero_based_branch_option_index",
                         "stage3_label_source": severity_source,
                         "stage3_applicability": "not_applicable" if dx == "1" else
                             "applicable" if dx in {"2", "3"} else "unknown",
                         "stage1_label_type": "diagnosis_proxy",
                         "diagnosis_source": DIAGNOSIS_FILE, "cdr_source": CDR_FILE},
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        records = compile_aibl(args.metadata_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"오류: {error}\n")
    print(f"JSONL {len(records)}건을 저장했습니다.")


if __name__ == "__main__":
    main()
