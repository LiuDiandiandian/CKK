"""Compile curated, machine-reviewed source annotations into OpenCKP packages."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import yaml

from ckk.models import KnowledgeEntry
from ckk.pack_loader import canonical, content_hash
from ckk.terminology import CLINICAL_METRIC_SPECS

ROOT = Path(__file__).resolve().parent
PACKS = {
    "HDP": ("obstetrics-hdp", "妊娠期高血压疾病"),
    "GDM": ("obstetrics-gdm", "妊娠期高血糖"),
    "PPH": ("obstetrics-pph-core", "产后出血预警"),
}
STAGES = {
    "pregnancy": ["all_pregnancy"],
    "through_birth": ["all_pregnancy", "intrapartum", "postpartum"],
    "postpartum": ["postpartum"],
    "early": ["trimester_1"],
    "second_third": ["trimester_2", "trimester_3"],
    "planning": ["preconception", "all_pregnancy"],
}
TIERS = {2: "national_guideline", 3: "intl_guideline", 4: "expert_consensus"}
DISCLAIMER = "具体诊疗与用药请由产科医护人员根据检查结果安排。"


def read_yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_yaml(path: Path, value):
    path.write_text(yaml.safe_dump(value, allow_unicode=True, sort_keys=False), encoding="utf-8")


def write_jsonl(path: Path, items):
    path.write_text("".join(canonical(item) + "\n" for item in items), encoding="utf-8")


def compile_entry(spec, source, pack, domain):
    entry_id = f"CKP-OBS-{domain}-{spec['id']:04d}"
    quote = spec["quote"]
    rule_id = f"RULE-{entry_id}" if "rule" in spec else None
    conditions = []
    for metric, op, value, unit in spec.get("conditions", []):
        known = CLINICAL_METRIC_SPECS.get(metric)
        conditions.append({"metric": metric, "operator": op, "value": value, "unit": unit,
                           "standard_code": known.code if known else None})
    contraindications = [
        {"item_name": name, "standard_code": code, "severity": severity, "reason": reason}
        for name, code, severity, reason in spec.get("contraindications", [])
    ]
    relations = [
        {"subject_code": left, "subject_name": left_name, "predicate": predicate,
         "object_code": right, "object_name": right_name}
        for left, left_name, predicate, right, right_name in spec.get("relations", [])
    ]
    measures = [
        {"action_text": text, "action_type": action, "standard_code": code, "dosage_spec": dosage}
        for action, text, code, dosage in spec["actions"]
    ]
    weeks = spec.get("weeks", [None, None])
    patient_summary, patient_action = spec["patient"]
    entry = {
        "entry_id": entry_id, "pack_id": pack, "version": "0.1.0",
        "clinical_topic": spec["topic"], "knowledge_level": spec.get("level", "L1"),
        "knowledge_type": spec.get("type", "recommendation"), "status": "auto_validated",
        "source": {
            "source_id": spec["source"], "title": source["title"], "organization": source["org"],
            "authority_tier": TIERS[source["rank"]], "priority_rank": source["rank"],
            "evidence_grade": spec.get("grade"), "recommendation_strength": spec.get("strength"),
            "publish_date": source["date"], "effective_date": source["date"],
            "review_due_date": "2027-12-30",
            "anchor": {"doc_file": source["url"], "section_path": spec["section"],
                       "page": spec.get("page"), "span_start": None, "span_end": None,
                       "verbatim_quote": quote, "quote_sha256": sha256(quote.encode("utf-8")).hexdigest()},
        },
        "applicability": {
            "specialty": "obstetrics", "gestational_weeks_min": weeks[0], "gestational_weeks_max": weeks[1],
            "stages": STAGES[spec.get("stage", "pregnancy")], "target_population": spec["population"],
            "exclusion_conditions": spec.get("exclusions", []),
        },
        "structured_logic": {
            "conditions": conditions, "condition_combinator": spec.get("combinator", "AND"),
            "recommended_actions": measures, "contraindications": contraindications,
            "is_red_flag": bool(spec.get("red_flags")), "deterministic_rule_id": rule_id,
        },
        "dual_expression": {
            "clinician_layer": spec["clinical"],
            "patient_layer": {"summary": patient_summary, "action_guide": patient_action,
                              "red_flag_prompts": spec.get("red_flags", []),
                              "prohibited_actions": spec.get("prohibited", []), "safety_disclaimer": DISCLAIMER},
        },
        "graph_relations": relations, "conflict_group_id": spec.get("group"),
        "governance": {"extractor_version": "curated-0.1.0", "reviews": []},
    }
    KnowledgeEntry.model_validate_json(canonical(entry))
    rule = None
    if rule_id:
        rule = {"rule_id": rule_id, "entry_id": entry_id, "logic": spec["rule"],
                "metrics": spec.get("observed", [part[0] for part in spec.get("conditions", [])]),
                "escalation": spec.get("escalation", "")}
    return entry, rule


def build():
    sources = read_yaml(ROOT / "source_catalog.yaml")
    mappings = (ROOT / "terminology.csv").read_text(encoding="utf-8")
    for domain, (pack_id, title) in PACKS.items():
        annotations = read_yaml(ROOT / f"{domain.lower()}_annotations.yaml")
        directory = ROOT / pack_id
        for folder in ("entries", "rules", "sources", "schema", "terminology", "tests"):
            (directory / folder).mkdir(exist_ok=True, parents=True)
        compiled = [compile_entry(spec, sources[spec["source"]], pack_id, domain)
                    for spec in annotations["entries"]]
        entries = [entry for entry, _ in compiled]
        rules = [rule for _, rule in compiled if rule]
        write_jsonl(directory / "entries/recommendations.jsonl", entries)
        write_yaml(directory / "entries/conflicts_resolution.yaml", annotations.get("conflicts", {}))
        write_yaml(directory / "sources/source_registry.yaml",
                   {entry["source"]["source_id"]: sources[entry["source"]["source_id"]] for entry in entries})
        write_jsonl(directory / "sources/span_anchors.jsonl", [
            {"entry_id": entry["entry_id"], **entry["source"]["anchor"]} for entry in entries
        ])
        (directory / "rules/triggers_redflags.json").write_text(canonical(rules) + "\n", encoding="utf-8")
        (directory / "terminology/mappings.csv").write_text(mappings, encoding="utf-8")
        for source in ("entry.schema.json", "core-medical.shacl.ttl"):
            copyfile(ROOT.parent / "spec" / source, directory / "schema" / source)
        tests = []
        for index, case in enumerate(annotations["tests"], start=1):
            tests.append({
                "case_id": f"{domain}-RULE-{index:02d}", "patient_metrics": case["metrics"],
                "proposed_medications": case.get("drugs", []),
                "expected": {"triggered_entry_ids": [f"CKP-OBS-{domain}-{i:04d}" for i in case["entries"]]},
            })
        write_yaml(directory / "tests/rule_cases.yaml", tests)
        write_yaml(directory / "manifest.yaml", {
            "pack_id": pack_id, "name": title, "version": "0.1.0", "specialty": "obstetrics",
            "description": "研究候选包。指南对照机器初审，待产科专家签审。",
            "created_at": "2026-12-30T00:00:00Z", "knowledge_cutoff_date": "2026-12-30",
            "entry_counts_by_level": dict(Counter(entry["knowledge_level"] for entry in entries)),
            "terminology_versions": {"ICD-10": "WHO ICD-10", "ATC": "WHO ATC/DDD",
                                     "LOINC": "LOINC identifiers from OpenCKP engineering contract"},
            "content_sha256": content_hash(directory),
        })


if __name__ == "__main__":
    build()
