"""다섯 코호트가 공유하는 질문과 진단별 선택지를 정의합니다."""

if __package__:
    from .fomo_diagnoses import FOMO_DIAGNOSES, FOMO_MEASURES
else:
    from fomo_diagnoses import FOMO_DIAGNOSES, FOMO_MEASURES

CDR_LEVELS = [0, 0.5, 1, 2, 3]
NOT_APPLICABLE = "해당 없음"
QUESTION_SCHEMA_VERSION = "common-brain-mri-three-stage-v2"
DEMENTIA_LEVELS = ["very_mild", "mild", "moderate", "severe"]
WHO_GRADES = [1, 2, 3, 4]
AIBL_DIAGNOSES = {"normal": "No disease (normal)", "MCI": "MCI", "AD": "AD"}
ADNI_DIAGNOSES = {"CN": "No disease (CN)", "AD": "AD", "MCI": "MCI",
                  "EMCI": "EMCI", "LMCI": "LMCI", "SMC": "SMC"}
COMMON_DIAGNOSES = {
    NOT_APPLICABLE: NOT_APPLICABLE,
    "AD": "Alzheimer's disease", "MCI": "Mild cognitive impairment",
    "EMCI": "Early mild cognitive impairment", "LMCI": "Late mild cognitive impairment",
    "SMC": "SMC",
    **FOMO_DIAGNOSES,
}
DIAGNOSIS_MEASURES = {**dict.fromkeys(("MCI", "EMCI", "LMCI", "SMC"), "global_cdr"), **FOMO_MEASURES}
TUMOR_COUNTS = range(1, 31)
SEVERITY_INSTRUCTIONS = (
    "What is the severity or grade for this case? Select an explicit criterion value for the diagnostic "
    "group selected in stage 2. If stage 1 is normal, answer 해당 없음. "
    "A group without a severity branch has no severity question."
)


def not_applicable_branch():
    """정상에서도 질문을 유지하고, 정보 결측(null)과 다른 명시적 정답을 제공합니다."""
    return {
        "type": "choice", "instructions": SEVERITY_INSTRUCTIONS,
        "criteria": [{"value": NOT_APPLICABLE, "text": NOT_APPLICABLE}],
        "measure": "not_applicable", "value_type": "category",
    }


def make_common_questions():
    # 입력 인자를 받지 않습니다. 출처·정답·가용 점수로 질문을 바꿀 수 없습니다.
    branches = {}
    branches[NOT_APPLICABLE] = not_applicable_branch()
    for diagnosis, measure in DIAGNOSIS_MEASURES.items():
        instructions = SEVERITY_INSTRUCTIONS
        if measure == "global_cdr":
            # 기존 AIBL 정답 유지: value는 CDR 선택지 인덱스, score는 실제 점수입니다.
            criteria = [{"value": index, "text": f"CDR {score}", "score": score}
                        for index, score in enumerate(CDR_LEVELS)]
            value_type = "zero_based_branch_option_index"
        elif measure == "dementia_severity_category":
            criteria = [{"value": value, "text": text} for value, text in zip(
                DEMENTIA_LEVELS, ["Very mild dementia", "Mild dementia", "Moderate dementia", "Severe dementia"])]
            value_type = "category"
        elif measure == "who_tumor_grade":
            criteria = [{"value": grade, "text": f"WHO grade {grade}"} for grade in WHO_GRADES]
            value_type = "integer"
        elif measure == "initial_brain_metastasis_count":
            criteria = [{"value": count, "text": f"{count} brain metastas{'is' if count == 1 else 'es'}"}
                        for count in TUMOR_COUNTS]
            instructions = "How many brain metastases were recorded at the initial evaluation for Gamma Knife radiosurgery?"
            value_type = "integer"
        else:
            raise ValueError(f"공통 중증도 척도가 정의되지 않았습니다: {measure}")
        if measure != "initial_brain_metastasis_count":
            criteria.append({"value": NOT_APPLICABLE, "text": NOT_APPLICABLE})
        branches[diagnosis] = {"type": "choice", "instructions": instructions,
                               "criteria": criteria, "measure": measure, "value_type": value_type}
    return {
        "stage1_condition_present": {
            "type": "choice", "instructions": "Does this case have a target disease or clinical condition?",
            "criteria": [{"value": False, "text": "No target condition / control"},
                         {"value": True, "text": "Target condition present"}]},
        "stage2_diagnosis": {
            "type": "choice", "depends_on": "stage1_condition_present",
            "instructions": "Which diagnostic group does this case belong to? If stage 1 is normal, answer 해당 없음.",
            "criteria": COMMON_DIAGNOSES},
        "stage3_severity": {
            "type": "conditional_choice", "depends_on": "stage2_diagnosis",
            "instructions": SEVERITY_INSTRUCTIONS,
            "branches": branches},
    }


COMMON_QUESTIONS = make_common_questions()
COMMON_REQUEST = {
    "state": {"task": "Evaluate the associated brain MRI scan."},
    "questions": COMMON_QUESTIONS,
}
