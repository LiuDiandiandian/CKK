"""Deterministic, side-effect-free evaluation of OpenCKP clinical rules."""

import math
import operator
from dataclasses import dataclass
from datetime import date
from typing import Literal

from pydantic import Field

from .models import ApplicabilityScope, EntryId, KnowledgeEntry, Model, Scalar
from .pack_loader import eligible_status
from .terminology import Terminology, atc_match, normalize_unit


class ClinicalRule(Model):
    rule_id: str
    entry_id: EntryId
    logic: dict
    metrics: list[str] = Field(default_factory=list)
    escalation: str = ""


class RedFlagAlert(Model):
    entry_id: EntryId
    rule_id: str
    observed: dict[str, Scalar]
    thresholds: list[dict]
    escalation: str


class ContraindicationAlert(Model):
    entry_id: EntryId
    medication: str
    atc_code: str
    severity: Literal["absolute", "relative"]
    reason: str
    alternative_entry_id: EntryId


class RuleEvalResult(Model):
    matched_rule_ids: list[str] = Field(default_factory=list)
    triggered_entry_ids: list[EntryId] = Field(default_factory=list)
    red_flags: list[RedFlagAlert] = Field(default_factory=list)
    contraindication_hits: list[ContraindicationAlert] = Field(default_factory=list)


_COMPARISONS = {
    "<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge,
    "==": operator.eq, "!=": operator.ne,
}
_ARITIES = {
    "var": (1, 2), "!": (1, 1), "!!": (1, 1), "in": (2, 2), "present": (1, 1),
    "gest_between": (3, 3), "atc_match": (2, 2), "normalize_unit": (3, 3),
    "and": (1, math.inf), "or": (1, math.inf),
    **{name: (2, 2) for name in _COMPARISONS},
}


def _operation(expression: dict) -> tuple[str, list]:
    if len(expression) != 1:
        raise ValueError("JSON Logic expressions must have one operator")
    name, args = next(iter(expression.items()))
    args = args if isinstance(args, list) else [args]
    if name not in _ARITIES or not _ARITIES[name][0] <= len(args) <= _ARITIES[name][1]:
        raise ValueError(f"Unknown operator or invalid arity: {name}")
    return name, args


def validate_logic(expression) -> None:
    if isinstance(expression, dict):
        _, args = _operation(expression)
        for arg in args:
            validate_logic(arg)
    elif isinstance(expression, list):
        for arg in expression:
            validate_logic(arg)


def evaluate(expression, data: dict):
    if isinstance(expression, list):
        return [evaluate(item, data) for item in expression]
    if not isinstance(expression, dict):
        return expression
    name, args = _operation(expression)
    if name in {"and", "or"}:
        for arg in args:
            value = evaluate(arg, data)
            if bool(value) == (name == "or"):
                return value
        return value
    values = [evaluate(arg, data) for arg in args]
    if name == "var":
        key, *default = values
        current = data
        for segment in str(key).split(".") if key else []:
            if not isinstance(current, dict) or segment not in current:
                return default[0] if default else None
            current = current[segment]
        return current
    if name in {"!", "!!"}:
        return bool(values[0]) == (name == "!!")
    if name == "present":
        return values[0] is not None
    if name == "gest_between":
        week, low, high = values
        return (week is None and low is None and high is None) or (
            isinstance(week, (int, float)) and not isinstance(week, bool)
            and (low is None or week >= low) and (high is None or week <= high)
        )
    if name == "atc_match":
        codes, prefix = values
        return atc_match(codes or [], prefix)
    if name == "normalize_unit":
        return normalize_unit(*values) if values[0] is not None else None
    if name == "in":
        return isinstance(values[1], (str, list)) and values[0] is not None and values[0] in values[1]
    left, right = values
    if left is None or right is None:
        return False
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    try:
        return _COMPARISONS[name](left, right)
    except TypeError:
        return False


def applies(entry: KnowledgeEntry, context: dict) -> bool:
    return applies_scope(entry.applicability, context)


def applies_scope(scope: ApplicabilityScope, context: dict) -> bool:
    if scope.specialty != context.get("specialty", "obstetrics"):
        return False
    week = context.get("gestational_weeks")
    if week is not None and not evaluate(
        {"gest_between": [week, scope.gestational_weeks_min, scope.gestational_weeks_max]}, {}
    ):
        return False
    stage = context.get("stage")
    if stage and stage not in scope.stages:
        if "all_pregnancy" not in scope.stages or stage not in {
            "trimester_1", "trimester_2", "trimester_3", "all_pregnancy", "intrapartum",
        }:
            return False
    excluded = set(scope.exclusion_conditions)
    conditions = context.get("conditions") or []
    if isinstance(conditions, str):
        conditions = [item.strip() for item in conditions.split(",")]
    return not excluded.intersection(conditions)


@dataclass
class RuleEngine:
    entries: dict[str, KnowledgeEntry]
    rules: tuple[ClinicalRule, ...]
    terminology: Terminology
    eval_date: date
    research: bool = False

    def evaluate(self, patient_metrics: dict, proposed_medications: list[str] | None = None,
                 context: dict | None = None) -> RuleEvalResult:
        context = {**(context or {}), **patient_metrics}
        medications = {
            name: self.terminology.align(name, "ATC") for name in proposed_medications or []
        }
        data = {**context, "proposed_medications": [code for code in medications.values() if code]}
        result = RuleEvalResult()
        triggered = set()
        for rule in self.rules:
            entry = self.entries[rule.entry_id]
            if not eligible_status(entry, research=self.research) or entry.knowledge_level not in {"L1", "L2"}:
                continue
            if not entry.source.effective_date <= self.eval_date <= entry.source.review_due_date:
                continue
            if not applies(entry, context) or not evaluate(rule.logic, data):
                continue
            result.matched_rule_ids.append(rule.rule_id)
            triggered.add(entry.entry_id)
            logic = entry.structured_logic
            if logic.is_red_flag:
                result.red_flags.append(RedFlagAlert(
                    entry_id=entry.entry_id, rule_id=rule.rule_id,
                    observed={key: data[key] for key in rule.metrics if key in data},
                    thresholds=[clause.model_dump(mode="json") for clause in logic.conditions],
                    escalation=rule.escalation,
                ))
            for item in logic.contraindications:
                for medication, code in medications.items():
                    if code and atc_match(code, item.standard_code):
                        result.contraindication_hits.append(ContraindicationAlert(
                            entry_id=entry.entry_id, medication=medication, atc_code=code,
                            severity=item.severity, reason=item.reason,
                            alternative_entry_id=entry.entry_id,
                        ))
        result.triggered_entry_ids = sorted(triggered)
        return result
