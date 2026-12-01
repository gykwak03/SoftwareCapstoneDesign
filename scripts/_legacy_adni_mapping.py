"""ADNI의 질환 Group을 유지하고 정상은 2·3단계 해당 없음으로 매핑합니다."""

import argparse
import csv
import json
from pathlib import Path

if __package__:
    from ._legacy_questions import (ADNI_DIAGNOSES, NOT_APPLICABLE,
                                  COMMON_QUESTIONS, COMMON_REQUEST, QUESTION_SCHEMA_VERSION)
else:
    from _legacy_questions import (ADNI_DIAGNOSES, NOT_APPLICABLE,
                                 COMMON_QUESTIONS, COMMON_REQUEST, QUESTION_SCHEMA_VERSION)

IMAGE_FILES = [
    "ADNI1_MP-RAGE_1_05_2025.csv",
    "ADNI2_MP-RAGE_1_05_2025.csv",
    "ADNI3_MPRAGE_1_05_2025.csv",
]
QUESTIONS = COMMON_QUESTIONS


def compile_adni(metadata_dir):
    metadata_dir = Path(metadata_dir)
    records, seen = [], {}
    for filename in IMAGE_FILES:
        with (metadata_dir / filename).open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            columns = reader.fieldnames or []
            required = {"Image Data ID", "Subject", "Visit", "Group"}
            if len(columns) != len(set(columns)) or not required <= set(columns):
                raise ValueError(f"{filename}: 필수 열이 없거나 열 이름이 중복됩니다.")

            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{filename}: CSV 행의 열 수가 맞지 않습니다.")
                image_id = row["Image Data ID"].strip()
                subject = row["Subject"].strip()
                visit = " ".join(row["Visit"].strip().lower().split())
                group = row["Group"].strip().upper()
                if not image_id or not subject or not visit:
                    raise ValueError(f"{filename}: 영상 ID·대상자·방문 정보가 비어 있습니다.")

                # 같은 영상이 여러 목록에 있으면 한 번만 저장합니다.
                identity = (subject, visit, group)
                if image_id in seen:
                    if seen[image_id] != identity:
                        raise ValueError(f"{filename}: 중복 영상의 대상자·방문·Group이 서로 다릅니다.")
                    continue
                seen[image_id] = identity

                # 연구용 규칙입니다. 1단계는 Group 기반 대리 레이블입니다.
                if group == "CN":
                    condition_present = False
                    severity_index = NOT_APPLICABLE
                    severity_source = "normal_not_applicable_rule"
                elif group in {"AD", "MCI", "EMCI", "LMCI", "SMC"}:
                    condition_present = True
                    severity_index = None
                    severity_source = "cdr_not_available"
                else:  # 아직 뜻을 정하지 않은 그룹은 임의로 질환에 포함하지 않습니다.
                    continue

                values = {"stage1_condition_present": condition_present,
                          "stage2_diagnosis": NOT_APPLICABLE if group == "CN" else group,
                          "stage3_severity": severity_index}
                records.append({
                    "schema_version": "adni-three-stage-v6",
                    "id": f"ADNI:{image_id}",
                    "request": COMMON_REQUEST,
                    "targets": {key: {"value": value, "observed": value is not None}
                                for key, value in values.items()},
                    "metadata": {"question_schema_version": QUESTION_SCHEMA_VERSION,
                                 "subject_id": subject, "image_id": image_id, "visit_code": visit,
                                 "split_group": f"ADNI:{subject}", "Group": group,
                                 "stage1_label_type": "group_proxy", "source_file": filename,
                                 "diagnosis_group_original": group,
                                 "stage3_value_type": "category" if group == "CN" else "zero_based_branch_option_index",
                                 "stage3_label_source": severity_source,
                                 "stage3_applicability": "not_applicable" if group == "CN" else "applicable"},
                })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        records = compile_adni(args.metadata_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"오류: {error}\n")
    print(f"JSONL {len(records)}건을 저장했습니다.")


if __name__ == "__main__":
    main()
