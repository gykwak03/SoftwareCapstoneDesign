"""FOMO의 원본 진단과 공통 선택지를 연결합니다."""

import csv
from pathlib import Path


def normalize_group(value):
    return " ".join(value.replace("’", "'").split()).casefold()


def load_diagnoses():
    """표에 명시된 같은 뜻의 표기만 한 진단으로 연결합니다."""
    titles, aliases, measures = {}, {}, {}
    with Path(__file__).with_suffix(".tsv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t", strict=True):
            key, title, alias_text, measure = (row[column] for column in ("key", "display", "aliases", "measure"))
            if None in row or not key or not title or key in titles:
                raise ValueError(f"fomo_diagnoses.tsv: 잘못되거나 중복된 선택지 {key!r}")
            titles[key] = title
            if measure:
                measures[key] = measure
            for name in (title, *(alias_text.split("|") if alias_text else [])):
                normalized = normalize_group(name)
                previous = aliases.setdefault(normalized, key)
                if previous != key:
                    raise ValueError(f"fomo_diagnoses.tsv: {name!r}은 여러 진단에 연결됩니다.")
    return titles, aliases, measures


FOMO_DIAGNOSES, FOMO_GROUPS, FOMO_MEASURES = load_diagnoses()
