"""Approval rules shared by the validator and the review workflow."""

import hashlib

from .models import ClinicalPathway, KnowledgeEntry
from .pack_loader import canonical

Asset = KnowledgeEntry | ClinicalPathway
PASS_DECISIONS = {"approved", "modified"}
MACHINE_ROLE = "machine_reviewer"


def is_machine_reviewer(role: str) -> bool:
    return role.strip().casefold().replace("-", "_").replace(" ", "_") == MACHINE_ROLE


def requires_dual_review(asset: Asset) -> bool:
    if isinstance(asset, ClinicalPathway):
        return True
    logic = asset.structured_logic
    # Changes to executable rules are covered by the approvals of their bound entries.
    return logic.is_red_flag or bool(logic.contraindications) or any(
        action.action_type == "medicate" for action in logic.recommended_actions
    )


def asset_digest(asset: Asset) -> str:
    content = asset.model_dump(mode="json", exclude={"status", "governance"})
    return hashlib.sha256(canonical(content).encode("utf-8")).hexdigest()


def review_cycle_start(asset: Asset) -> int:
    return max((event.after_review_count for event in asset.governance.arbitrations
                if event.decision == "reopen_review"), default=0)


def approved_reviewers(asset: Asset) -> set[str]:
    digest = asset_digest(asset)
    same_revision = {}
    for review in asset.governance.reviews[review_cycle_start(asset):]:
        reviewer = review.reviewer_id.strip().casefold()
        if not reviewer or not review.role.strip() or is_machine_reviewer(review.role):
            continue
        if review.decision == "rejected":
            same_revision.clear()
        if review.decision == "modified" and review.modified_fields:
            same_revision.clear()
        if review.reviewed_content_sha256 in {None, digest}:
            same_revision[reviewer] = review.decision
    return {reviewer for reviewer, decision in same_revision.items() if decision in PASS_DECISIONS}
