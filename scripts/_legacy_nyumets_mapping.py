"""NYUMets MRI 검사 목록과 환자 요약을 연결해 3단계 JSONL을 만듭니다."""

import argparse
import csv
import json
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

if __package__:
    from .aibl_mapping import read_csv
    from ._legacy_questions import COMMON_REQUEST, QUESTION_SCHEMA_VERSION, TUMOR_COUNTS
else:
    from aibl_mapping import read_csv
    from _legacy_questions import COMMON_REQUEST, QUESTION_SCHEMA_VERSION, TUMOR_COUNTS

IMAGE_FILE = "20220915_imaging.csv"
PATIENT_FILE = "20220804_individual.csv"
MODALITIES = ("T1", "CT1", "T2", "FLAIR", "RTSTRUCT_MRI")
SCHEMA_VERSION = "nyumets-three-stage-v2"

# NYUMets 공식 변수 설명의 primary_histology 코드 순서입니다.
PRIMARY_CANCERS = {
    "1": ("lung_cancer", "Lung cancer"),
    "2": ("melanoma", "Melanoma"),
    "3": ("breast_cancer", "Breast cancer"),
    "4": ("synovial_sarcoma", "Synovial sarcoma"),
    "5": ("gastrointestinal_cancer", "Gastrointestinal cancer"),
    "6": ("renal_cell_carcinoma", "Renal cell carcinoma"),
    "7": ("uterine_cancer", "Uterine cancer"),
    "8": ("ovarian_cancer", "Ovarian cancer"),
    "9": ("pancreatic_cancer", "Pancreatic cancer"),
    "10": ("prostate_cancer", "Prostate cancer"),
    "11": ("bladder_cancer", "Bladder cancer"),
    "12": ("testicular_cancer", "Testicular cancer"),
    "13": ("lymphoma", "Lymphoma"),
}
PRIMARY_CANCER_QUESTION = {
    "type": "choice",
    "instructions": "What primary cancer is documented for this patient?",
    "criteria": {key: name for key, name in PRIMARY_CANCERS.values()},
}


def integer(value):
    """CSV의 빈 값, 미확인 값과 0.0 같은 정수 표기를 처리합니다."""
    try:
        number = Decimal(value.strip())
    except InvalidOperation:
        return None
    if number.is_finite() and number == number.to_integral_value():
        return int(number)
    return None


def compile_nyumets(metadata_dir):
    metadata_dir = Path(metadata_dir)
    patients = {}
    for row in read_csv(metadata_dir / PATIENT_FILE, ["patient_identifier", "primary_cancer", "num_tumors_init"]):
        patient_id = row["patient_identifier"].strip()
        if not patient_id or patient_id in patients:
            raise ValueError(f"{PATIENT_FILE}: 환자 번호가 비어 있거나 중복되었습니다.")
        patients[patient_id] = row

    studies = read_csv(metadata_dir / IMAGE_FILE, ["PatientID", "StudyID", "DaysToImageFromGKS", *MODALITIES])
    day_zero_ct1 = Counter(
        row["PatientID"].strip() for row in studies
        if integer(row["CT1"]) == 1 and integer(row["DaysToImageFromGKS"]) == 0
    )
    records, seen = [], set()
    for study in studies:
        patient_id = study["PatientID"].strip()
        study_id = study["StudyID"].strip()
        if not study_id or study_id in seen or patient_id not in patients:
            raise ValueError(f"{IMAGE_FILE}: 검사 번호가 비어 있거나 중복되었거나 연결된 환자가 없습니다.")
        seen.add(study_id)

        patient = patients[patient_id]
        raw_code = integer(patient["primary_cancer"])
        primary_cancer, _ = PRIMARY_CANCERS.get(str(raw_code), (None, None))
        days = integer(study["DaysToImageFromGKS"])
        modalities = [name for name in MODALITIES if integer(study[name]) == 1]
        count, count_source = None, "study_outside_initial_count_rule"
        if days == 0 and "CT1" in modalities:
            if day_zero_ct1[patient_id] > 1:
                count_source = "ambiguous_day_zero_ct1_study"
            else:
                raw_count = integer(patient["num_tumors_init"])
                if raw_count in TUMOR_COUNTS:
                    count, count_source = raw_count, "num_tumors_init"
                else:
                    count_source = "initial_count_missing_or_out_of_range"

        values = {"stage1_condition_present": True, "stage2_diagnosis": "brain_metastases", "stage3_severity": count}
        records.append({
            "schema_version": SCHEMA_VERSION,
            "id": f"NYUMets:{study_id}",
            "request": COMMON_REQUEST,
            "targets": {name: {"value": value, "observed": value is not None} for name, value in values.items()},
            "auxiliary_questions": {"primary_cancer": PRIMARY_CANCER_QUESTION},
            "auxiliary_targets": {"primary_cancer": {"value": primary_cancer, "observed": primary_cancer is not None}},
            "metadata": {
                "question_schema_version": QUESTION_SCHEMA_VERSION,
                "subject_id": patient_id,
                "image_id": study_id,
                "split_group": f"NYUMets:{patient_id}",
                "modalities_available": modalities,
                "days_from_first_gamma_knife": days,
                "stage1_label_type": "brain_metastases_cohort",
                "primary_cancer_code": raw_code,
                "stage3_label_source": count_source,
                "stage3_value_type": "integer",
                "stage3_measure": "initial_brain_metastasis_count",
                "image_list_source": IMAGE_FILE,
                "label_source": PATIENT_FILE,
            },
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        records = compile_nyumets(args.metadata_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"오류: {error}\n")
    print(f"JSONL {len(records)}건을 저장했습니다.")


if __name__ == "__main__":
    main()
