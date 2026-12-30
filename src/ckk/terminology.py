"""Clinical terminology, unit normalization, and medication matching."""

import csv
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from difflib import SequenceMatcher
from pathlib import Path


@dataclass(frozen=True)
class MetricSpec:
    code: str
    unit: str
    lower: float
    upper: float


CLINICAL_METRIC_SPECS = {
    "SBP": MetricSpec("LOINC:8480-6", "mmHg", 40, 300),
    "DBP": MetricSpec("LOINC:8462-4", "mmHg", 20, 200),
    "gestational_weeks": MetricSpec("LOINC:11884-4", "week", 0, 45),
    "fasting_glucose": MetricSpec("LOINC:1558-6", "mmol/L", 1, 35),
    "ogtt_1h_glucose": MetricSpec("LOINC:20438-8", "mmol/L", 1, 40),
    "ogtt_2h_glucose": MetricSpec("LOINC:20436-2", "mmol/L", 1, 40),
    "hba1c": MetricSpec("LOINC:4548-4", "%", 3, 20),
    "proteinuria_24h": MetricSpec("LOINC:2889-4", "g/24h", 0, 30),
    "platelet_count": MetricSpec("LOINC:777-3", "10^9/L", 5, 1000),
    "postpartum_blood_loss": MetricSpec("LOINC:55429-5", "mL", 0, 10000),
}

_ATC = re.compile(r"^[A-Z](?:\d{2}(?:[A-Z](?:[A-Z](?:\d{2})?)?)?)?$")


def normalize_name(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def normalize_unit(value: float, from_unit: str, to_unit: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("Unit conversion requires a numeric measurement")
    source, target = normalize_name(from_unit), normalize_name(to_unit)
    if source == target:
        return float(value)
    number = Decimal(str(value))
    for large, small, scale in (("mmol/l", "mg/dl", 18), ("g/24h", "mg/24h", 1000)):
        if (source, target) == (small, large):
            return float(number / scale)
        if (source, target) == (large, small):
            return float(number * scale)
    raise ValueError(f"Incompatible units: {from_unit} → {to_unit}")


def atc_match(codes: str | list[str], prefix: str) -> bool:
    expected = prefix.upper().removeprefix("ATC:")
    if not _ATC.fullmatch(expected):
        return False
    for code in [codes] if isinstance(codes, str) else codes:
        actual = code.upper().removeprefix("ATC:")
        if _ATC.fullmatch(actual) and actual.startswith(expected):
            return True
    return False


class Terminology:
    def __init__(self, paths: list[Path] | None = None):
        self.aliases = {
            normalize_name(name): spec.code for name, spec in CLINICAL_METRIC_SPECS.items()
        }
        for path in paths or []:
            with path.open(encoding="utf-8", newline="") as source:
                for row in csv.DictReader(source):
                    names = [row["term"], *row.get("aliases", "").split("|")]
                    for name in names:
                        if not name.strip():
                            continue
                        key, code = normalize_name(name), row["standard_code"].upper()
                        previous = self.aliases.setdefault(key, code)
                        if previous != code:
                            raise ValueError(f"Ambiguous terminology mapping: {name}")

    def align(self, name: str, system: str | None = None, *, fuzzy: bool = False) -> str | None:
        key = normalize_name(name)
        code = self.aliases.get(key)
        upper = key.upper()
        if code is None and (
            upper in self.aliases.values()
            or (upper.startswith("ATC:") and _ATC.fullmatch(upper[4:]))
        ):
            code = upper
        if code and (system is None or code.startswith(system + ":")):
            return code
        if not fuzzy or not key:
            return None
        scores: dict[str, float] = {}
        for alias, candidate in self.aliases.items():
            if system is None or candidate.startswith(system + ":"):
                ratio = SequenceMatcher(None, key, alias).ratio()
                scores[candidate] = max(scores.get(candidate, 0), ratio)
        ranked = sorted(scores, key=lambda candidate: (-scores[candidate], candidate))
        if ranked and scores[ranked[0]] >= 0.88:
            if len(ranked) == 1 or scores[ranked[0]] - scores[ranked[1]] >= 0.05:
                return ranked[0]
        return None
