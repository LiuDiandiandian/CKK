"""Deterministic stepping through a reviewed OpenCKP pathway."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

from pydantic import Field

from .governance import approved_reviewers
from .models import ClinicalPathway, Model, PathwayNode, Scalar
from .pack_loader import eligible_status
from .retriever import permitted
from .rule_engine import ContraindicationAlert, RuleEngine, applies_scope, evaluate
from .terminology import atc_match


class ContraindicationBlock(Model):
    node_id: str
    contraindication: ContraindicationAlert


class TimeWindowAlert(Model):
    node_id: str
    time_window_min: int
    elapsed_min: float | None
    status: Literal["unknown", "due_soon", "due", "overdue"]


class PathwayStep(Model):
    current_node: PathwayNode
    next_nodes: list[PathwayNode]
    contraindication_blocks: list[ContraindicationBlock]
    bound_entry_ids: list[str]
    time_window_alert: TimeWindowAlert | None
    escalation_required: bool
    pending_checks: dict[str, list[str]] = Field(default_factory=dict)


def _time_alert(node: PathwayNode, elapsed: Scalar | None) -> TimeWindowAlert | None:
    limit = node.time_window_min
    if limit is None:
        return None
    if elapsed is None:
        status = "unknown"
    elif not isinstance(elapsed, (float, int)) or isinstance(elapsed, bool) or not isfinite(elapsed) or elapsed < 0:
        raise ValueError("elapsed_min must be a finite nonnegative number")
    elif elapsed > limit:
        status = "overdue"
    elif elapsed == limit:
        status = "due"
    elif limit - elapsed <= min(5, limit * 0.2):
        status = "due_soon"
    else:
        return None
    return TimeWindowAlert(node_id=node.node_id, time_window_min=limit, elapsed_min=elapsed, status=status)


@dataclass
class PathwayEngine:
    pathways: dict[str, ClinicalPathway]
    rule_engine: RuleEngine

    def step(self, pathway_id: str, current_node_id: str | None = None,
             patient_metrics: dict[str, Scalar] | None = None,
             proposed_medications: list[str] | None = None,
             completed_actions: list[str] | None = None) -> PathwayStep:
        pathway = self.pathways.get(pathway_id)
        if (pathway is None or not eligible_status(pathway, research=self.rule_engine.research)
                or (pathway.status == "published" and len(approved_reviewers(pathway)) < 2)):
            raise ValueError(f"Pathway is unavailable: {pathway_id}")
        metrics = patient_metrics or {}
        if not applies_scope(pathway.applicability, metrics):
            raise ValueError(f"Pathway does not apply to the supplied patient context: {pathway_id}")
        nodes = {node.node_id: node for node in pathway.nodes}
        current = nodes.get(pathway.start_node_id if current_node_id is None else current_node_id)
        if current is None:
            raise ValueError(f"Unknown node in pathway {pathway_id}: {current_node_id}")

        terminology = self.rule_engine.terminology
        proposed = list(proposed_medications or [])
        completed = completed_actions or []
        data = {**metrics, "completed_actions": completed, "proposed_medications": [
            code for name in proposed if (code := terminology.align(name, "ATC"))
        ]}
        rules = {rule.rule_id: rule for rule in self.rule_engine.rules
                 if self.rule_engine.entries[rule.entry_id].pack_id == pathway.pack_id}

        def bound(node):
            ids = list(node.entry_ids)
            if node.rule_id:
                ids.append(rules[node.rule_id].entry_id)
            return dict.fromkeys(ids)

        def eligible_entries(node):
            return [entry for key in bound(node)
                    if (entry := self.rule_engine.entries.get(key)) is not None
                    and permitted(entry, metrics, "clinician", self.rule_engine.eval_date,
                                  research=self.rule_engine.research)
                    and (pathway.status != "published" or approved_reviewers(entry))]

        checks = {}
        blocks = []
        matched = []
        defaults = []
        current_entries = eligible_entries(current)
        if len(current_entries) != len(bound(current)):
            raise ValueError(f"Current node has inapplicable or unavailable evidence: {current.node_id}")

        def missing(node):
            return [check for check in node.required_checks if check not in completed]

        current_missing = missing(current)
        if current_missing:
            checks[current.node_id] = current_missing
        elif current.node_type != "terminal":
            for transition in sorted(pathway.transitions, key=lambda edge: edge.priority):
                if transition.from_node_id != current.node_id:
                    continue
                if transition.condition_logic is not None and not evaluate(transition.condition_logic, data):
                    continue
                target = nodes[transition.to_node_id]
                entries = eligible_entries(target)
                if len(entries) != len(bound(target)):
                    continue
                actions = [action for entry in entries for action in entry.structured_logic.recommended_actions
                           if action.action_type == "medicate"] if target.node_type == "action" else []
                codes = [terminology.align(action.standard_code or action.action_text, "ATC") for action in actions]
                if target.rule_id or actions:
                    evaluated = self.rule_engine.evaluate(metrics, list(dict.fromkeys([
                        *proposed, *(code for code in codes if code),
                    ])))
                    hits = [hit for hit in evaluated.contraindication_hits
                            if any(code is None or atc_match(hit.atc_code, code) for code in codes)]
                    if hits:
                        blocks.extend(ContraindicationBlock(node_id=target.node_id, contraindication=hit)
                                      for hit in hits)
                        continue
                    if target.rule_id and rules[target.rule_id].entry_id not in evaluated.triggered_entry_ids:
                        continue
                if pending := missing(target):
                    checks[target.node_id] = pending
                    continue
                candidates = defaults if transition.condition_logic is None else matched
                if target not in candidates:
                    candidates.append(target)

        following = matched or defaults
        evidence_ids = dict.fromkeys(key for node in (current, *following) for key in bound(node))
        return PathwayStep(
            current_node=current, next_nodes=following,
            contraindication_blocks=list({(block.node_id, block.contraindication.entry_id,
                                          block.contraindication.atc_code): block for block in blocks}.values()),
            bound_entry_ids=list(evidence_ids), time_window_alert=_time_alert(current, metrics.get("elapsed_min")),
            escalation_required=any(node.node_type == "escalate" for node in (current, *following)),
            pending_checks=checks,
        )
