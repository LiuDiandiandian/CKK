"""Read, verify, and compare OpenCKP directories."""

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

from .models import ClinicalPathway, EntryStatus, KnowledgeEntry, PackManifest


def canonical(value) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False, default=_encode_date,
    )


def _encode_date(value) -> str:
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def read_data(path: Path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    content = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return json.loads(content)
    return yaml.safe_load(content)


def content_hash(directory: Path) -> str:
    material = {}
    for folder in ("entries", "rules", "pathways"):
        for path in sorted((directory / folder).rglob("*")):
            if path.is_file() and path.suffix in {".jsonl", ".json", ".yaml", ".yml"}:
                material[path.relative_to(directory).as_posix()] = read_data(path)
    return hashlib.sha256(canonical(material).encode("utf-8")).hexdigest()


def entry_files(directory: Path) -> list[Path]:
    return sorted(path for path in (directory / "entries").glob("*.jsonl")
                  if path.name != "concepts_relations.jsonl")


def raw_entries(directory: Path) -> list:
    return [record for path in entry_files(directory) for record in read_data(path)]


def pathway_files(directory: Path) -> list[Path]:
    return sorted(path for path in (directory / "pathways").rglob("*")
                  if path.is_file() and path.suffix in {".json", ".yaml", ".yml"})


def read_optional(path: Path, default):
    return read_data(path) if path.is_file() else default


def eligible_status(entry: KnowledgeEntry | ClinicalPathway, *, research: bool = False) -> bool:
    return entry.status == EntryStatus.PUBLISHED or (
        research and entry.status == EntryStatus.AUTO_VALIDATED
    )


@dataclass(frozen=True)
class Pack:
    directory: Path
    manifest: PackManifest
    entries: tuple[KnowledgeEntry, ...]
    rules: tuple[dict, ...]
    conflicts: dict[str, str]
    pathways: tuple[ClinicalPathway, ...] = ()


def load_pack(directory: Path, *, verify_hash: bool = True) -> Pack:
    manifest = PackManifest.model_validate_json(canonical(read_data(directory / "manifest.yaml")))
    if verify_hash and content_hash(directory) != manifest.content_sha256:
        raise ValueError(f"Content hash mismatch: {directory}")
    entries = tuple(KnowledgeEntry.model_validate_json(canonical(row)) for row in raw_entries(directory))
    rules = read_optional(directory / "rules/triggers_redflags.json", [])
    conflicts = read_optional(directory / "entries/conflicts_resolution.yaml", {})
    pathways = tuple(ClinicalPathway.model_validate_json(canonical(read_data(path)))
                     for path in pathway_files(directory))
    return Pack(directory, manifest, entries, tuple(rules), conflicts, pathways)


def diff_packs(before: Pack, after: Pack) -> dict:
    old = {entry.entry_id: entry.model_dump(mode="json") for entry in before.entries}
    new = {entry.entry_id: entry.model_dump(mode="json") for entry in after.entries}
    return {
        "from_version": before.manifest.version,
        "to_version": after.manifest.version,
        "added": sorted(new.keys() - old.keys()),
        "removed": sorted(old.keys() - new.keys()),
        "changed": {
            key: {field: {"before": old[key][field], "after": new[key][field]}
                  for field in old[key] if old[key][field] != new[key][field]}
            for key in sorted(old.keys() & new.keys()) if old[key] != new[key]
        },
        "rules_changed": before.rules != after.rules,
        "conflicts_changed": before.conflicts != after.conflicts,
    }
