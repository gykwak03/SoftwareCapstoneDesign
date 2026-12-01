"""PPMI MRI 목록과 GDS 표를 영상 ID로 연결해 질문·정답 JSONL을 만듭니다."""

import argparse
import csv
import json
from pathlib import Path

if __package__:
    from .aibl_mapping import normalize, read_csv
    from ._legacy_questions import NOT_APPLICABLE, COMMON_REQUEST, QUESTION_SCHEMA_VERSION
else:
    from aibl_mapping import normalize, read_csv
    from _legacy_questions import NOT_APPLICABLE, COMMON_REQUEST, QUESTION_SCHEMA_VERSION

IMAGE_FILE = "20260610_PPMI_6_25_2026.csv"
GDS_FILE = "PPMI_GDS_from_XML.csv"
SCHEMA_VERSION = "ppmi-three-stage-v3"
GDS_SCORES = {str(score): score for score in range(16)}
GDS_QUESTION = {
    "type": "choice",
    "instructions": (
        "What was the total score on the 15-item Geriatric Depression Scale (GDS-15) "
        "for depressive symptoms at the baseline visit? Answer for both Parkinson's disease "
        "and control participants when a score is available."
    ),
    "criteria": [{"value": score, "text": f"{score} GDS-15 {'point' if score == 1 else 'points'}"}
                 for score in GDS_SCORES.values()],
    "measure": "gds15_total",
    "value_type": "integer",
}


def normalize_visit(value):
    visit = value.strip().upper()
    return "BL" if visit == "BASELINE" else visit


def compile_ppmi(metadata_dir):
    metadata_dir = Path(metadata_dir)
    key_columns = ["Image Data ID", "Subject", "Group", "Visit"]
    images = read_csv(metadata_dir / IMAGE_FILE, key_columns + ["Acq Date", "Description", "Format"])

    gds_by_image = {}
    for row in read_csv(metadata_dir / GDS_FILE, key_columns + ["GDTOTAL", "source_xml"]):
        image_id = row["Image Data ID"].strip()
        if not image_id or image_id in gds_by_image:
            raise ValueError(f"{GDS_FILE}: 영상 ID가 비어 있거나 중복되었습니다.")
        gds_by_image[image_id] = row

    records, seen = [], set()
    for image in images:
        image_id = image["Image Data ID"].strip()
        subject = image["Subject"].strip()
        group = image["Group"].strip()
        visit = normalize_visit(image["Visit"])
        if not image_id or not subject or image_id in seen:
            raise ValueError(f"{IMAGE_FILE}: 영상·대상자 ID가 비어 있거나 영상 ID가 중복되었습니다.")
        seen.add(image_id)
        if group not in {"PD", "Control"} or visit != "BL":
            raise ValueError(f"{IMAGE_FILE}: PD·Control 초기 방문만 지원합니다.")

        gds = gds_by_image.get(image_id)
        score = None
        if gds is not None:
            if (gds["Subject"].strip(), gds["Group"].strip(), normalize_visit(gds["Visit"])) != (subject, group, visit):
                raise ValueError(f"{GDS_FILE}: 같은 영상 ID의 대상자·그룹·방문 정보가 영상 목록과 다릅니다.")
            score = GDS_SCORES.get(normalize(gds["GDTOTAL"]))

        is_pd = group == "PD"
        values = {
            "stage1_condition_present": is_pd,
            "stage2_diagnosis": "PD" if is_pd else NOT_APPLICABLE,
            "stage3_severity": None if is_pd else NOT_APPLICABLE,
        }
        records.append({
            "schema_version": SCHEMA_VERSION,
            "id": f"PPMI:{image_id}",
            "request": COMMON_REQUEST,
            "targets": {name: {"value": value, "observed": value is not None} for name, value in values.items()},
            "auxiliary_questions": {"gds15_total": GDS_QUESTION},
            "auxiliary_targets": {"gds15_total": {"value": score, "observed": score is not None}},
            "metadata": {
                "question_schema_version": QUESTION_SCHEMA_VERSION,
                "subject_id": subject,
                "image_id": image_id,
                "split_group": f"PPMI:{subject}",
                "visit_code": visit,
                "acq_date": image["Acq Date"].strip(),
                "image_description": image["Description"].strip(),
                "image_format": image["Format"].strip(),
                "Group": group,
                "stage1_label_type": "group_proxy",
                "stage3_measure": None if is_pd else "not_applicable",
                "stage3_value_type": "unavailable" if is_pd else "category",
                "stage3_label_source": "pd_severity_not_available" if is_pd else "normal_not_applicable_rule",
                "gds15_label_source": f"{GDS_FILE}:GDTOTAL" if score is not None else None,
                "gds_source_xml": gds["source_xml"].strip() if gds is not None else None,
                "image_list_source": IMAGE_FILE,
            },
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        records = compile_ppmi(args.metadata_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"오류: {error}\n")
    print(f"JSONL {len(records)}건을 저장했습니다.")


if __name__ == "__main__":
    main()
