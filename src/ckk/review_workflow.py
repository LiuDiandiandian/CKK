"""CSV-based human review and transactional publication of OpenCKP assets."""

import csv
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from tempfile import mkdtemp

import yaml

from .governance import (
    PASS_DECISIONS, Asset, approved_reviewers, asset_digest, is_machine_reviewer, requires_dual_review, review_cycle_start,
)
from .models import ClinicalPathway, EntryStatus, KnowledgeEntry, ReviewArbitration, ReviewSignature
from .pack_loader import canonical, content_hash, entry_files, load_pack, pathway_files, raw_entries, read_data
from .validator import validate_pack

_SIGNING_COLUMNS = ("reviewer_id", "reviewer_role", "decision", "modified_content",
                    "review_comment", "review_duration_sec")
_COLUMNS = (
    "asset_type", "asset_id", "status", "asset_revision_sha256", "source_titles", "source_anchors",
    "structured_content", "clinician_text", "patient_text", *_SIGNING_COLUMNS,
)
_PENDING = {"draft", "auto_validated", "first_reviewed", "dual_reviewed"}
_IMMUTABLE = {"entry_id", "pathway_id", "pack_id", "version", "status", "governance"}


def _kind(asset: Asset) -> str:
    return "entry" if isinstance(asset, KnowledgeEntry) else "pathway"


def _id(asset: Asset) -> str:
    return asset.entry_id if isinstance(asset, KnowledgeEntry) else asset.pathway_id


def _editable_fields(asset: Asset) -> set[str]:
    return set(type(asset).model_fields) - _IMMUTABLE


def export_review_sheet(directory: Path, output: Path, *, only_pending: bool = False) -> int:
    pack = load_pack(directory)
    resolved_output, package = output.resolve(), directory.resolve()
    if resolved_output.is_relative_to(package):
        relative = resolved_output.relative_to(package)
        if relative.parts and relative.parts[0] in {"manifest.yaml", "entries", "rules", "pathways"}:
            raise ValueError("The review sheet cannot be written over the package manifest or content")
    entries = {entry.entry_id: entry for entry in pack.entries}
    rules = {rule["rule_id"]: rule["entry_id"] for rule in pack.rules}
    count = 0
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_COLUMNS)
        writer.writeheader()
        for asset in (*pack.entries, *pack.pathways):
            if only_pending and asset.status not in _PENDING:
                continue
            if isinstance(asset, KnowledgeEntry):
                evidence = [asset]
                content = asset.structured_logic.model_dump(mode="json")
            else:
                ids = dict.fromkeys(entry_id for node in asset.nodes
                                    for entry_id in [*node.entry_ids, rules.get(node.rule_id)])
                evidence = [entries[key] for key in ids if key in entries]
                content = {
                    "start_node_id": asset.start_node_id,
                    "nodes": [node.model_dump(mode="json") for node in asset.nodes],
                    "transitions": [edge.model_dump(mode="json") for edge in asset.transitions],
                    "evidence_logic": {entry.entry_id: entry.structured_logic.model_dump(mode="json")
                                       for entry in evidence},
                }
            writer.writerow({
                "asset_type": _kind(asset), "asset_id": _id(asset), "status": asset.status.value,
                "asset_revision_sha256": asset_digest(asset),
                "source_titles": "；".join(dict.fromkeys(entry.source.title for entry in evidence)),
                "source_anchors": canonical([entry.source.anchor.model_dump(mode="json") for entry in evidence]),
                "structured_content": canonical(content),
                "clinician_text": "\n".join(entry.dual_expression.clinician_layer for entry in evidence),
                "patient_text": canonical([entry.dual_expression.patient_layer.model_dump(mode="json")
                                           for entry in evidence]),
            })
            count += 1
    return count


def _signing_rows(sheet: Path) -> list[dict[str, str]]:
    with sheet.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"asset_type", "asset_id", "asset_revision_sha256", *_SIGNING_COLUMNS}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("Review sheet is missing required columns")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("Review sheet has duplicate columns")
        rows = []
        for row in reader:
            if None in row or any(row[key] is None for key in required):
                raise ValueError(f"Malformed review row {reader.line_num}")
            row = {key: row[key].strip() for key in required}
            if any(row[key] for key in _SIGNING_COLUMNS):
                rows.append(row)
        return rows


def _merge(current: dict, changes: dict) -> dict:
    updated = current.copy()
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(current.get(key), dict):
            updated[key] = _merge(current[key], value)
        else:
            updated[key] = value
    return updated


def _differences(before, after, path="") -> list[str]:
    if isinstance(before, dict) and isinstance(after, dict):
        return [change for key in sorted(before.keys() | after.keys())
                for change in _differences(before.get(key), after.get(key), f"{path}.{key}" if path else key)]
    if isinstance(before, list) and isinstance(after, list) and len(before) == len(after):
        return [change for index, (left, right) in enumerate(zip(before, after))
                for change in _differences(left, right, f"{path}[{index}]")]
    return [path] if before != after else []


def _sign(asset: Asset, row: dict[str, str]) -> Asset:
    reviewer, role, decision = (row[key] for key in ("reviewer_id", "reviewer_role", "decision"))
    if not reviewer or not role or is_machine_reviewer(role):
        raise ValueError("A nonempty human reviewer ID and role are required; machine_reviewer is forbidden")
    if decision not in PASS_DECISIONS | {"rejected"}:
        raise ValueError(f"Invalid review decision: {decision}")
    if asset.status in {"rejected", "deprecated"}:
        raise ValueError("Rejected or deprecated assets cannot be signed in the current review cycle")
    if "expected_cycle_start" in row and (
        asset.status not in _PENDING or row["expected_cycle_start"] != str(review_cycle_start(asset))
    ):
        raise ValueError("The review cycle changed; reopen the review card")
    digest = asset_digest(asset)
    if row["asset_revision_sha256"] != digest:
        raise ValueError("Asset content changed since export; re-export before reviewing it")
    if decision == "approved" and reviewer.casefold() in approved_reviewers(asset):
        raise ValueError("This reviewer already approved the same asset revision")
    comment = row["review_comment"]
    if decision == "rejected" and not comment:
        raise ValueError("A rejection requires a review_comment")
    if not row["review_duration_sec"].isdecimal():
        raise ValueError("review_duration_sec must be a recorded nonnegative integer")
    duration = int(row["review_duration_sec"])
    changed = []
    if decision == "modified":
        patch = json.loads(row["modified_content"])
        if not isinstance(patch, dict) or not patch or patch.keys() - _editable_fields(asset):
            raise ValueError("modified_content must be a JSON object containing editable fields only")
        before = asset.model_dump(mode="json")
        asset = type(asset).model_validate_json(canonical(_merge(before, patch)))
        changed = _differences(before, asset.model_dump(mode="json"))
        if not changed:
            raise ValueError("Use approved when the content did not change")
    elif row["modified_content"]:
        raise ValueError("modified_content is allowed only for the modified decision")
    asset.governance.reviews.append(ReviewSignature(
        reviewer_id=reviewer, role=role, decision=decision, modified_fields=changed,
        review_duration_sec=duration, timestamp=datetime.now(timezone.utc), review_comment=comment or None,
        reviewed_content_sha256=asset_digest(asset),
    ))
    if decision == "rejected":
        asset.status = EntryStatus.REJECTED
    elif not requires_dual_review(asset):
        asset.status = EntryStatus.PUBLISHED
    elif len(approved_reviewers(asset)) >= 2:
        asset.status = EntryStatus.DUAL_REVIEWED
        # The transaction's strict validation is the publication gate.
        asset.status = EntryStatus.PUBLISHED
    else:
        asset.status = EntryStatus.FIRST_REVIEWED
    return asset


def _arbitrate(asset: Asset, row: dict[str, str]) -> Asset:
    digest = asset_digest(asset)
    if row["asset_revision_sha256"] != digest or asset.status != EntryStatus.REJECTED:
        raise ValueError("Arbitration requires the current revision of a rejected asset")
    if row["expected_review_count"] != str(len(asset.governance.reviews)):
        raise ValueError("The review history changed; reopen the arbitration card")
    if is_machine_reviewer(row["reviewer_role"]):
        raise ValueError("Arbitration requires a human reviewer")
    last = asset.governance.arbitrations[-1] if asset.governance.arbitrations else None
    if last and last.after_review_count == len(asset.governance.reviews):
        raise ValueError("An arbitration is already recorded for this review cycle")
    asset.governance.arbitrations.append(ReviewArbitration(
        reviewer_id=row["reviewer_id"], role=row["reviewer_role"],
        decision=row["decision"], reason=row["review_comment"],
        reviewed_content_sha256=digest, after_review_count=len(asset.governance.reviews),
        timestamp=datetime.now(timezone.utc),
    ))
    if row["decision"] == "reopen_review":
        asset.status = EntryStatus.DRAFT
    return asset


def _apply_rows(directory, rows, apply_decision):
    assets = {}
    files = {}
    for path in entry_files(directory):
        records = read_data(path)
        files[path] = records
        for index, raw in enumerate(records):
            entry = KnowledgeEntry.model_validate_json(canonical(raw))
            assets[("entry", entry.entry_id)] = (path, index, entry)
    for path in pathway_files(directory):
        pathway = ClinicalPathway.model_validate_json(canonical(read_data(path)))
        files[path] = [pathway.model_dump(mode="json")]
        assets[("pathway", pathway.pathway_id)] = (path, 0, pathway)

    touched = set()
    for row in rows:
        key = (row["asset_type"], row["asset_id"])
        if key not in assets:
            raise ValueError(f"Unknown review asset: {key}")
        path, index, asset = assets[key]
        try:
            asset = apply_decision(asset, row)
        except ValueError as exc:
            raise ValueError(f"{key[0]} {key[1]}: {exc}") from exc
        assets[key] = path, index, asset
        files[path][index] = asset.model_dump(mode="json", exclude_none=False)
        touched.add(path)
    for path in sorted(touched):
        records = files[path]
        if path.suffix == ".jsonl":
            text = "".join(canonical(record) + "\n" for record in records)
        elif path.suffix == ".json":
            text = canonical(records[0]) + "\n"
        else:
            text = yaml.safe_dump(records[0], allow_unicode=True, sort_keys=False)
        path.write_text(text, encoding="utf-8")


def import_review_sheet(directory: Path, sheet: Path) -> int:
    return apply_review_rows(directory, _signing_rows(sheet))


def apply_review_rows(directory: Path, rows: list[dict[str, str]]) -> int:
    return _apply_review_transaction(directory, rows, _sign)


def record_arbitration(directory: Path, row: dict[str, str]) -> None:
    _apply_review_transaction(directory, [row], _arbitrate)


def _apply_review_transaction(directory: Path, rows, apply_decision) -> int:
    if not rows:
        return 0
    directory = directory.resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("The package must be a directory")
    lock = directory.with_name(f".{directory.name}.review.lock")
    with lock.open("x", encoding="utf-8"):
        pass
    try:
        original_hash = content_hash(directory)
        original_manifest = (directory / "manifest.yaml").read_bytes()
        load_pack(directory)
        staging = Path(mkdtemp(prefix=f".{directory.name}.review-", dir=directory.parent)).resolve()
        staged, backup = staging / "package", staging / "original"
        installed = False
        try:
            shutil.copytree(directory, staged)
            _apply_rows(staged, rows, apply_decision)
            manifest_path = staged / "manifest.yaml"
            manifest = read_data(manifest_path)
            manifest["entry_counts_by_level"] = dict(Counter(entry["knowledge_level"] for entry in raw_entries(staged)))
            manifest["content_sha256"] = content_hash(staged)
            manifest_path.write_text(yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False), encoding="utf-8")
            report = validate_pack(staged, strict=True)
            if not report.passed:
                raise ValueError(report.model_dump_json())
            if (content_hash(directory) != original_hash
                    or (directory / "manifest.yaml").read_bytes() != original_manifest):
                raise ValueError("The original package changed during review import")
            directory.rename(backup)
            try:
                staged.rename(directory)
            except BaseException:
                backup.rename(directory)
                raise
            installed = True
        finally:
            # A failed rollback must leave the moved original available for recovery.
            if installed or not backup.exists():
                shutil.rmtree(staging)
    finally:
        lock.unlink()
    return len(rows)


def review_statistics(directory: Path) -> dict:
    pack = load_pack(directory)
    decisions = Counter()
    rejection_reasons = Counter()
    pairs = defaultdict(list)
    duration = modified = editable = 0
    for asset in (*pack.entries, *pack.pathways):
        by_revision = defaultdict(dict)
        cycle_starts = sorted({0, *(item.after_review_count for item in asset.governance.arbitrations
                                    if item.decision == "reopen_review")})
        for index, review in enumerate(asset.governance.reviews):
            reviewer = review.reviewer_id.strip().casefold()
            if (not reviewer or not review.role.strip() or is_machine_reviewer(review.role)
                    or review.decision not in PASS_DECISIONS | {"rejected"}):
                continue
            decisions[review.decision] += 1
            duration += review.review_duration_sec
            editable += len(_editable_fields(asset))
            changed = {field.split(".", 1)[0].split("[", 1)[0] for field in review.modified_fields}
            modified += len(changed & _editable_fields(asset))
            if review.decision == "rejected":
                rejection_reasons[review.review_comment or "未记录原因"] += 1
            # For each revision, retain the first independent judgement per reviewer.
            if review.reviewed_content_sha256 is not None:
                cycle = max(start for start in cycle_starts if start <= index)
                by_revision[(cycle, review.reviewed_content_sha256)].setdefault(reviewer, review.decision in PASS_DECISIONS)
        for reviewers in by_revision.values():
            for first, second in combinations(sorted(reviewers), 2):
                pairs[(first, second)].append((reviewers[first], reviewers[second]))
    count = decisions.total()
    agreement = []
    for (first, second), judgments in sorted(pairs.items()):
        n = len(judgments)
        observed = sum(left == right for left, right in judgments) / n
        p_first = sum(left for left, _ in judgments) / n
        p_second = sum(right for _, right in judgments) / n
        expected = p_first * p_second + (1 - p_first) * (1 - p_second)
        agreement.append({"reviewer_ids": [first, second], "paired_count": n, "observed_agreement": observed,
                          "cohens_kappa": (observed - expected) / (1 - expected) if expected < 1 else None})
    return {
        "review_count": count, "decision_counts": dict(decisions),
        "approval_rate": sum(decisions[key] for key in PASS_DECISIONS) / count if count else None,
        "field_modification_rate": modified / editable if editable else None,
        "field_rate_unit": "editable_top_level_fields_per_review",
        "mean_review_duration_sec": duration / count if count else None,
        "rejection_reasons": dict(rejection_reasons),
        "cohens_kappa": agreement[0]["cohens_kappa"] if len(agreement) == 1 else None,
        "agreement_by_reviewer_pair": agreement,
    }
