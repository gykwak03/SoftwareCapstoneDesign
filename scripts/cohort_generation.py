"""Generate cohort-specific typed questions for all eleven supplied cohorts.

Legacy modules are used only for their reviewed ID/visit joins, never as output
schemas. Additional cohort records are metadata rows, not verified image counts.
"""
import copy
import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from .schema import score, shuffled_request, sample_choices, target, validate_record

COHORTS = ("AIBL", "ADNI", "FOMO300K", "NYUMets", "PPMI", "CANDI", "CCNMD", "COBRE", "DecNef", "MCICShare", "NUSDAST")
VERSION = "cohort-typed-questions-v1"
SIBLINGS = {"SCZ-SIB", "CON-SIB", "Sibling_of_Schizophrenia_Strict", "Sibling_of_No_Known_Disorder"}

def rows(path, skip=0):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t" if str(path).endswith(".tsv") else ",")
        for _ in range(skip):
            next(reader, None)
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{reader.line_num}: malformed row")
            yield row

def number(raw, lower=0, upper=None, integer=True):
    try:
        value = Decimal(str(raw).strip())
    except InvalidOperation:
        return None
    if not value.is_finite() or value < lower or (upper is not None and value > upper):
        return None
    if integer and value != value.to_integral_value():
        return None
    return int(value) if integer else float(value)

def bounded_question(instructions, measure, lower, upper):
    return score(instructions, [f"{value} points" for value in range(lower, upper + 1)],
                 measure, list(range(lower, upper + 1)))

def bounded_target(raw, lower, upper, source, reason="observed"):
    value = number(raw, lower, upper)
    return target(None if value is None else value - lower, raw_score=raw, source_file=source,
                  reason=reason if value is not None else "missing_invalid_or_out_of_range")

def base_questions(choices):
    return {"condition_present": {"type": "noul", "instructions":
                "Does the clinical record identify a target clinical condition? Family membership alone is not a diagnosis."},
            "diagnosis": {"type": "choice", "instructions":
                "Which documented diagnostic or study group applies to this case?", "criteria": choices}}

def make_record(cohort, identifier, subject, questions, targets, seed, metadata=None):
    result = {"schema_version": VERSION, "id": f"{cohort}:{identifier}",
              "request": shuffled_request(questions, f"{cohort}:{identifier}", seed), "targets": targets,
              "metadata": {"cohort": cohort, "subject_id": subject, "image_id": identifier,
                           "split_group": f"{cohort}:{subject}",
                           "label_basis": "clinical_record_not_lesion_annotation", **(metadata or {})}}
    validate_record(result)
    return result

def adapt_existing(cohort, root, seed=17, image_selection="all", soop_labels=None):
    from ._legacy_questions import NOT_APPLICABLE
    from .fomo_diagnoses import FOMO_DIAGNOSES
    if cohort == "ADNI":
        from ._legacy_adni_mapping import compile_adni
        records = compile_adni(root)
        choices = {"CN": "Cognitively Normal", "AD": "Alzheimer's disease", "MCI": "Mild Cognitive Impairment",
                   "EMCI": "Early Mild Cognitive Impairment", "LMCI": "Late Mild Cognitive Impairment", "SMC": "Subjective Memory Complaints"}
    elif cohort == "PPMI":
        from ._legacy_ppmi_mapping import compile_ppmi
        records, choices = compile_ppmi(root), {"CN": "Control", "PD": "Parkinson's disease"}
    elif cohort == "NYUMets":
        from ._legacy_nyumets_mapping import compile_nyumets, PRIMARY_CANCER_QUESTION
        records, choices = compile_nyumets(root), {"brain_metastases": "Brain metastases"}
    else:
        from ._legacy_fomo_mapping import iter_fomo
        records = iter_fomo(root, image_selection=image_selection, soop_labels=soop_labels)
        choices = {("CN" if key == NOT_APPLICABLE else key): text for key, text in FOMO_DIAGNOSES.items()}
        choices["CN"] = "Control / no target condition"
    questions = base_questions(choices)
    if cohort == "FOMO300K":
        questions["dementia_category"] = score("What dementia severity category is explicitly documented?", [
            "Very mild dementia", "Mild dementia", "Moderate dementia", "Severe dementia"], "documented_dementia_category")
        questions["who_grade"] = score("What WHO tumor grade is explicitly documented?", [
            "WHO grade 1", "WHO grade 2", "WHO grade 3", "WHO grade 4"], "documented_who_grade", [1, 2, 3, 4])
    elif cohort == "PPMI":
        questions["gds15"] = bounded_question("What is the recorded GDS-15 depressive symptom total (not Parkinson motor severity)?", "GDTOTAL", 0, 15)
    elif cohort == "NYUMets":
        questions["primary_cancer"] = copy.deepcopy(PRIMARY_CANCER_QUESTION)
        questions["metastasis_count"] = score("How many brain metastases were documented at the initial Gamma Knife evaluation?", [
            f"{n} brain metastases" for n in range(1, 31)], "initial_brain_metastasis_count", list(range(1, 31)))
    for old in records:
        values = old["targets"]
        diagnosis = values["stage2_diagnosis"]["value"]
        diagnosis = "CN" if diagnosis == NOT_APPLICABLE else diagnosis
        targets = {"condition_present": target(values["stage1_condition_present"]["value"]), "diagnosis": target(diagnosis)}
        q = copy.deepcopy(questions)
        if cohort == "FOMO300K":
            q["diagnosis"]["criteria"] = sample_choices(choices, diagnosis, old["id"], seed)
            measure, value = old["metadata"]["stage3_measure"], values["stage3_severity"]["value"]
            dementia = ["very_mild", "mild", "moderate", "severe"]
            targets["dementia_category"] = target(dementia.index(value) if measure == "dementia_severity_category" and value in dementia else None,
                reason="explicit_group_category" if measure == "dementia_severity_category" else "no_applicable_observed_category")
            targets["who_grade"] = target(value - 1 if measure == "who_tumor_grade" and type(value) is int else None,
                reason="explicit_group_grade" if measure == "who_tumor_grade" else "no_applicable_observed_grade")
        elif cohort == "PPMI":
            value = next(iter(old["auxiliary_targets"].values()))["value"]
            targets["gds15"] = target(value)
        elif cohort == "NYUMets":
            targets["primary_cancer"] = copy.deepcopy(next(iter(old["auxiliary_targets"].values())))
            value = values["stage3_severity"]["value"]
            targets["metastasis_count"] = target(value - 1 if type(value) is int else None,
                reason=old["metadata"].get("stage3_label_source", "legacy_initial_visit_match"))
        metadata = {**old["metadata"], "image_link_status": "metadata_inventory_requires_actual_image_manifest"}
        if cohort == "FOMO300K":
            metadata["grade_is_not_independent_of_diagnosis"] = True
            metadata["distractor_seed"] = seed
        yield make_record(cohort, old["metadata"]["image_id"], old["metadata"]["subject_id"], q, targets, seed, metadata)

def merged_measurements(measurements, id_column, columns):
    """Use a repeated assessment only when every nonblank value agrees; never first-row wins."""
    grouped = defaultdict(lambda: defaultdict(set))
    for row in measurements:
        for column in columns:
            value = row.get(column, "").strip()
            if value:
                grouped[row[id_column].strip()][column].add(value)
    return {identifier: {column: next(iter(values)) if len(values) == 1 else ""
                        for column, values in columns_map.items()} for identifier, columns_map in grouped.items()}

def additional(cohort, root, seed=17):
    root = Path(root)
    if cohort == "CANDI":
        file, id_col, diagnosis_col = "CANDI_SchizophreniaBulletin2008.csv", "MR ID", "Group"
        choices = {"Normal": "Normal control", "Schizophrenia": "Schizophrenia",
                   "Bipolar Disorder: With Psychosis": "Bipolar disorder with psychosis",
                   "Bipolar Disorder: Without Psychosis": "Bipolar disorder without psychosis"}
        controls = {"Normal"}
    elif cohort == "CCNMD":
        file, id_col, diagnosis_col = "participants.tsv", "participant_id", "condit"
        choices = {"SCZ": "Schizophrenia", "SCZ-SIB": "Sibling of schizophrenia participant",
                   "CON": "Control", "CON-SIB": "Sibling of control participant"}
        controls = {"CON"}
    elif cohort == "COBRE":
        file, id_col, diagnosis_col = "cobre_demographics_t1.csv", "Anonymized ID", "Subject Type"
        choices = {"Control": "Control", "Schizophrenia": "Schizophrenia", "Schizoaffective": "Schizoaffective disorder", "Bipolar": "Bipolar disorder"}
        controls = {"Control"}
    elif cohort == "DecNef":
        file, id_col, diagnosis_col = "participants.tsv", "participant_id", "diag"
        choices = {"0": "Healthy control", "1": "Autism spectrum disorder", "2": "Major depressive disorder",
                   "3": "Obsessive compulsive disorder", "4": "Schizophrenia", "5": "Pain",
                   "6": "Stroke", "7": "Bipolar disorder", "8": "Dysthymia", "99": "Other recorded condition"}
        controls = {"0"}
    elif cohort == "MCICShare":
        file, id_col, diagnosis_col = "MCIC_cleaned_240105.csv", "Anonymized ID", "Subject Type"
        choices, controls = {"Control": "Control", "Patient": "Schizophrenia"}, {"Control"}
    else:
        file, id_col, diagnosis_col = "NUSDAST_phenotype.csv", "participant_id", "dx"
        choices = {"Schizophrenia_Strict": "Schizophrenia", "No_Known_Disorder": "No known disorder",
                   "Sibling_of_Schizophrenia_Strict": "Sibling of schizophrenia participant",
                   "Sibling_of_No_Known_Disorder": "Sibling of control participant"}
        controls = {"No_Known_Disorder"}
    participants = list(rows(root / file))
    questions, measurements, score_specs = base_questions(choices), {}, {}
    if cohort == "CCNMD":
        for column in ("saps7", "saps20", "saps25", "saps34", "sans8", "sans13", "sans17", "sans22", "sans25"):
            score_specs[column] = (column, 0, 5, file)
        measurements = {r[id_col].strip(): r for r in participants}
    elif cohort == "COBRE":
        source = "1139_PANSS_20210127.csv"
        with (root / source).open(encoding="utf-8-sig", newline="") as stream:
            table = list(csv.reader(stream))
        names = ["id", "group", "study", "total", "positive", "negative", "general"]
        data = [dict(zip(names, row[:7])) for row in table[2:]]
        measurements = merged_measurements(data, "id", names[3:])
        score_specs = {"panss_total": ("total", 30, 210, source), "panss_positive": ("positive", 7, 49, source),
                       "panss_negative": ("negative", 7, 49, source), "panss_general": ("general", 16, 112, source)}
    elif cohort == "DecNef":
        aliases = {"PANSS Total (Positive + Negative + General)": "panss_total", "PANSS Positive Total": "panss_positive",
                   "PANSS Negative Total": "panss_negative", "PANSS General Total": "panss_general",
                   "PANSS positive scale": "panss_positive", "PANSS negative scale": "panss_negative",
                   "PANSS general psychopathology scale": "panss_general", "PANSS-positive": "panss_positive",
                   "PANSS-negative": "panss_negative", "PANSS-general psychopathology scales": "panss_general",
                   "BDI-II": "bdi2", "bdi": "bdi2"}
        data = []
        for source in sorted(root.glob("sup*.tsv")):
            for raw in rows(source):
                normalized = {"participant_id": raw["participant_id"], "source": source.name}
                for old, key in aliases.items():
                    if old in raw:
                        normalized[key] = raw[old]
                data.append(normalized)
        limits = {"panss_total": (30, 210), "panss_positive": (7, 49), "panss_negative": (7, 49),
                  "panss_general": (16, 112), "bdi2": (0, 63)}
        measurements = merged_measurements(data, "participant_id", limits)
        score_specs = {key: (key, lo, hi, "sup1.tsv~sup9.tsv (column-name matched)") for key, (lo, hi) in limits.items()}
    elif cohort == "MCICShare":
        # Keep the recorded composite values; do not invent clinical tier thresholds.
        columns = {"positive_symptoms": "Positive Symptoms", "negative_symptoms": "Negative Symptoms", "disorganized_symptoms": "Disorganized Symptoms"}
        for key, column in columns.items():
            values = sorted({v for r in participants if (v := number(r.get(column), integer=False)) is not None})
            if values:
                questions[key] = score(f"What is the documented {column.lower()} composite score?", [str(v) for v in values], column, values)
        measurements = {(r[id_col].strip(), r.get("Visit", "").strip()): r for r in participants}
    for key, (column, lower, upper, _) in score_specs.items():
        questions[key] = bounded_question(f"What is the documented {key.replace('_', ' ')} assessment value?", column, lower, upper)
    seen = set()
    for r in participants:
        identifier, group = r[id_col].strip(), r[diagnosis_col].strip()
        visit = r.get("Visit", "").strip()
        record_id = f"{identifier}:{visit}" if visit else identifier
        if not identifier or record_id in seen:
            raise ValueError(f"{cohort}: missing or duplicate subject/visit")
        seen.add(record_id)
        diagnosis = group if group in choices else None
        condition = None if diagnosis is None or group in SIBLINGS else group not in controls
        targets = {"condition_present": target(condition, reason="sibling_status_not_a_diagnosis" if group in SIBLINGS else "documented_group"),
                   "diagnosis": target(diagnosis)}
        measurement_key = (identifier, visit) if cohort == "MCICShare" else identifier
        matched = measurements.get(measurement_key, {})
        for key, (column, lower, upper, source) in score_specs.items():
            targets[key] = bounded_target(matched.get(column, ""), lower, upper, source)
            targets[key]["source_column"] = column
        if cohort == "MCICShare":
            for key in questions:
                if key in targets:
                    continue
                raw = matched.get(questions[key]["measure"], "")
                value = number(raw, integer=False)
                targets[key] = target(questions[key]["numeric_values"].index(value) if value is not None else None,
                                      raw_score=raw, source_file=file)
        yield make_record(cohort, record_id, identifier, questions, targets, seed,
                          {"source_file": file, "group_original": group, "visit_code": visit,
                           "image_link_status": "metadata_only_requires_image_manifest",
                           "clinical_time_alignment": "not_established",
                           "repeated_scores_policy": "mask_conflicting_measurements_never_first_row"})

def iter_cohort(cohort, metadata_root, seed=17, max_gap_days=90, image_selection="all", soop_labels=None):
    root = Path(metadata_root) / cohort
    if cohort == "AIBL":
        from .aibl_mapping import compile_aibl
        yield from compile_aibl(root, seed, max_gap_days)
    elif cohort in ("ADNI", "PPMI", "NYUMets", "FOMO300K"):
        yield from adapt_existing(cohort, root, seed, image_selection, soop_labels)
    elif cohort in COHORTS:
        yield from additional(cohort, root, seed)
    else:
        raise ValueError(f"unsupported cohort: {cohort}")
