"""FOMO의 영상과 원본 진단 그룹을 연결해 영상별 3단계 질문 JSONL을 만듭니다."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path, PurePosixPath
import tempfile

if __package__:
    from ._legacy_questions import (NOT_APPLICABLE, COMMON_QUESTIONS, COMMON_REQUEST,
                                  QUESTION_SCHEMA_VERSION)
    from .fomo_diagnoses import FOMO_GROUPS, normalize_group
else:
    from _legacy_questions import (NOT_APPLICABLE, COMMON_QUESTIONS, COMMON_REQUEST,
                                 QUESTION_SCHEMA_VERSION)
    from fomo_diagnoses import FOMO_GROUPS, normalize_group


PARTICIPANT_FILE = "participants.tsv"
IMAGE_FILE = "mapping.tsv"
KEY_COLUMNS = ("dataset", "participant_id", "session_id")
SCHEMA_VERSION = "fomo-three-stage-v6"
OASIS1 = "PT028_OASIS1"
BTC_POSTOP = "PT030_OpenNeuro/ds002080"
TUMOR_WHO = "PT030_OpenNeuro/ds004910"
SOOP = "PT030_OpenNeuro/ds004889"
SOOP_LABEL_FILE = "soop_ds004889_1.1.2_acute_stroke.tsv"
ARC = "PT030_OpenNeuro/ds004884"
YALE_METS = "PT035_Yale_Brain_Mets_Longitudinal"

# 3단계는 CDR 수치가 아니라 FOMO group에 명시된 치매 등급입니다.
DEMENTIA_GRADES = {
    "very_mild_dementia": "very_mild",
    "mild_dementia": "mild",
    "moderate_dementia": "moderate",
}
# 병명에서 숫자를 추정하지 않고, 확인된 출처의 명시적 등급만 사용합니다.
EXPLICIT_TUMOR_GRADES = {
    BTC_POSTOP: {
        "meningioma i": 1, "meningioma ii": 2, "ependymoma ii": 2, "glioma ii": 2,
        "oligodendroglioma ii": 2, "oligo-astrocytoma ii": 2, "anaplastic astrocytoma iii": 3,
    },
    TUMOR_WHO: {
        "glioma who ii": 2, "glioma who iii": 3, "glioma who iv": 4, "meningioma who i": 1,
    },
}
CONTROL_GROUPS = {
    "control", "cn", "hc", "healthy control", "health control", "normal", "nondemented",
    "neurotypical", "typically developing", "never-depressed control",
}
SOURCE_DIAGNOSES = {
    (YALE_METS, "brain tumor"): "brain_metastases",
    (ARC, "stroke"): "chronic_stroke",
    ("PT030_OpenNeuro/ds005917", "bp"): "bipolar_disorder",
    ("PT030_OpenNeuro/ds006156", "t1d"): "type_1_diabetes",
    ("PT030_OpenNeuro/ds005026", "nh"): NOT_APPLICABLE,
}
QUESTIONS = COMMON_QUESTIONS


def read_tsv(path, required_columns):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t", strict=True)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)) or not set(required_columns) <= set(columns):
            raise ValueError(f"{path.name}: 필수 열이 없거나 열 이름이 중복됩니다.")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path.name}:{reader.line_num}: TSV 행의 열 수가 맞지 않습니다.")
            yield row


def identity(row):
    key = tuple(row[column].strip() for column in KEY_COLUMNS)
    if not all(key):
        raise ValueError("dataset·participant_id·session_id는 비어 있을 수 없습니다.")
    return key


def label_group(dataset, raw_group, acute_stroke=None):
    group = normalize_group(raw_group)
    if dataset == SOOP and group == "stroke":
        if acute_stroke == "1":
            return True, "acute_ischemic_stroke", None, "group_has_no_explicit_severity"
        return None, None, None, "soop_acute_stroke_unconfirmed"
    diagnosis = SOURCE_DIAGNOSES.get((dataset, group), FOMO_GROUPS.get(group))
    severity, severity_source = None, "group_has_no_explicit_severity"
    if group in CONTROL_GROUPS or diagnosis == NOT_APPLICABLE:
        return False, NOT_APPLICABLE, NOT_APPLICABLE, "normal_not_applicable_rule"
    if diagnosis is None:
        return None, None, None, "group_missing_or_unresolved"
    if dataset == OASIS1 and group in DEMENTIA_GRADES:
        severity = DEMENTIA_GRADES[group]
        severity_source = "participants.tsv:group:dementia_category"
    elif group in EXPLICIT_TUMOR_GRADES.get(dataset, {}):
        severity = EXPLICIT_TUMOR_GRADES[dataset][group]
        severity_source = "participants.tsv:group:explicit_tumor_grade"
    elif group == "anaplastic astrocytoma ii-iii":
        severity_source = "ambiguous_grade_range"
    elif group in DEMENTIA_GRADES or any(group in grades for grades in EXPLICIT_TUMOR_GRADES.values()):
        severity_source = "severity_source_dataset_not_verified"
    return True, diagnosis, severity, severity_source


def iter_fomo(metadata_dir, image_selection="all", summary=None, soop_labels=None):
    """영상별 정답을 생성하고 픽셀과 원본 임상 기록은 모델 입력에서 제외합니다."""
    if image_selection not in {"t1w", "all"}:
        raise ValueError("image_selection은 t1w 또는 all이어야 합니다.")
    metadata_dir = Path(metadata_dir)
    if soop_labels is None:
        default_soop_labels = metadata_dir / SOOP_LABEL_FILE
        if default_soop_labels.is_file():
            soop_labels = default_soop_labels
    acute_stroke_by_subject = {}
    if soop_labels is not None:
        for row in read_tsv(Path(soop_labels), ("participant_id", "acuteischaemicstroke")):
            subject = row["participant_id"].strip()
            if not subject or subject in acute_stroke_by_subject:
                raise ValueError("SOOP 표의 participant_id가 비어 있거나 중복되었습니다.")
            acute_stroke_by_subject[subject] = row["acuteischaemicstroke"].strip()

    participants = {}
    for row in read_tsv(metadata_dir / PARTICIPANT_FILE, (*KEY_COLUMNS, "group")):
        key = identity(row)
        if key in participants:
            raise ValueError(f"participants.tsv: 대상자·세션 연결 키가 중복됩니다: {key}")
        participants[key] = row

    stats = Counter()
    seen_images, subjects, sessions = set(), set(), set()
    diagnoses, measures, unmatched = Counter(), Counter(), Counter()
    sessions_by_measure = {}
    required = (*KEY_COLUMNS, "new_path", "modality")
    if soop_labels is not None:
        required += ("old_path",)
    for image in read_tsv(metadata_dir / IMAGE_FILE, required):
        stats["input_images"] += 1
        key = identity(image)
        dataset_path = PurePosixPath(key[0])
        relative_path = PurePosixPath(image["new_path"].strip())
        for path in (dataset_path, relative_path):
            if (not path.parts or path.is_absolute() or ".." in path.parts
                    or any(character in str(path) for character in ("\\", ":"))):
                raise ValueError("mapping.tsv: FOMO 루트 아래의 상대 영상 경로가 필요합니다.")
        image_path = (dataset_path / relative_path).as_posix()
        # Windows에서도 같은 파일로 해석되는 경로를 한 번만 허용합니다.
        path_key = image_path.casefold()
        if path_key in seen_images:
            raise ValueError("mapping.tsv: FOMO 루트 기준 영상 경로가 중복됩니다.")
        seen_images.add(path_key)
        if key not in participants:
            raise ValueError(f"mapping.tsv: 일치하는 participants 행이 없습니다: {key}")
        if image_selection == "t1w" and not (
                image["modality"].strip() == "anat" and image_path.endswith("_T1w.nii.gz")):
            stats["excluded_non_t1w"] += 1
            continue

        raw_group = participants[key]["group"]
        group = normalize_group(raw_group)
        acute_stroke = None
        diagnosis_source = PARTICIPANT_FILE
        if key[0] == SOOP and group == "stroke" and soop_labels is not None:
            original_subjects = [
                part for part in PurePosixPath(image["old_path"].replace("\\", "/")).parts[:-1]
                if part.startswith("sub-")
            ]
            if len(original_subjects) == 1:
                acute_stroke = acute_stroke_by_subject.get(original_subjects[0])
                if acute_stroke == "1":
                    diagnosis_source = "SOOP:participants.tsv:acuteischaemicstroke"
        elif (key[0], group) in SOURCE_DIAGNOSES:
            diagnosis_source = "source_cohort_and_group"
        condition, diagnosis, severity, source = label_group(key[0], raw_group, acute_stroke)
        branch = QUESTIONS["stage3_severity"]["branches"].get(diagnosis, {})
        measure = branch.get("measure")
        severity_label = None if severity is None else next(
            criterion["text"] for criterion in branch["criteria"] if criterion["value"] == severity)
        values = {"stage1_condition_present": condition, "stage2_diagnosis": diagnosis,
                  "stage3_severity": severity}
        split_group = f"FOMO300K:{key[0]}:{key[1]}"
        stats["output_images"] += 1
        stats["stage3_observed" if severity is not None else "stage3_null"] += 1
        if severity == NOT_APPLICABLE:
            stats["stage3_not_applicable"] += 1
        if summary is not None:
            subjects.add(split_group)
            session = (split_group, key[2])
            sessions.add(session)
            diagnoses[diagnosis or "unknown"] += 1
            if diagnosis is None:
                unmatched[group or "(empty)"] += 1
            if severity is not None:
                measures[measure] += 1
                sessions_by_measure.setdefault(measure, set()).add(session)

        yield {
            "schema_version": SCHEMA_VERSION,
            "id": f"FOMO300K:{key[0]}:{relative_path.as_posix()}",
            "request": COMMON_REQUEST,
            "targets": {name: {"value": value, "observed": value is not None}
                        for name, value in values.items()},
            "metadata": {
                "question_schema_version": QUESTION_SCHEMA_VERSION,
                "dataset": key[0], "subject_id": key[1], "visit_code": key[2],
                "image_id": f"{key[0]}:{relative_path.as_posix()}", "image_path": image_path,
                "image_path_base": "fomo_root_relative", "image_path_dataset_relative": relative_path.as_posix(),
                "modality": image["modality"],
                "split_group": split_group,
                "group": raw_group, "group_normalized": group,
                "stage1_label_type": "group_proxy",
                "stage1_condition_scope": "study_target_conditions",
                "stage2_label_type": "source_diagnosis",
                "diagnosis_group_original": "normal" if condition is False else raw_group or None,
                "stage3_value_type": branch.get("value_type", "unavailable"),
                "stage3_measure": measure, "stage3_label_source": source,
                "stage3_label": severity_label,
                "stage3_allowed_values": [criterion["value"] for criterion in branch.get("criteria", [])],
                "stage3_raw_value": severity,
                "stage3_applicability": "not_applicable" if condition is False else
                    "applicable" if measure else "unknown" if diagnosis is None else "no_defined_measure",
                "diagnosis_source": diagnosis_source, "image_source": IMAGE_FILE,
                "image_selection": image_selection,
            },
        }
    if not stats["output_images"]:
        raise ValueError("조건에 맞는 영상이 없습니다. 입력 TSV와 영상 선택 조건을 확인하세요.")
    if summary is not None:
        summary.update(dict(stats))
        summary["output_subjects"] = len(subjects)
        summary["output_subject_sessions"] = len(sessions)
        summary["by_diagnosis"] = dict(diagnoses)
        summary["unmapped_images_by_group"] = dict(unmatched)
        summary["stage3_by_measure"] = dict(measures)
        summary["stage3_subject_sessions_by_measure"] = {
            measure: len(matched_sessions) for measure, matched_sessions in sessions_by_measure.items()
        }


def compile_fomo(metadata_dir, image_selection="all", summary=None, soop_labels=None):
    return list(iter_fomo(metadata_dir, image_selection, summary, soop_labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-selection", choices=["t1w", "all"], default="all")
    parser.add_argument("--soop-labels", type=Path, help="SOOP 원본 participants.tsv (선택)")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(f"기존 출력 파일을 덮어쓰지 않습니다: {args.output}")
        summary = {}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        records = iter_fomo(args.metadata_dir, args.image_selection, summary, args.soop_labels)
        request_json = json.dumps(COMMON_REQUEST, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=args.output.parent, delete=False) as file:
            temp_path = Path(file.name)
            try:
                for record in records:
                    del record["request"]
                    data = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                    file.write(data[:-1] + ',"request":' + request_json + "}\n")
                file.close()
                if os.name == "nt":
                    temp_path.rename(args.output)
                else:
                    os.link(temp_path, args.output)
            finally:
                file.close()
                temp_path.unlink(missing_ok=True)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"오류: {error}\n")
    # CLI 요약은 Windows 콘솔 인코딩과 무관하게 JSON으로 읽을 수 있게 출력합니다.
    print(json.dumps(summary, ensure_ascii=True, sort_keys=True))


if __name__ == "__main__":
    main()
