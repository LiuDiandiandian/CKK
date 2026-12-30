import hashlib
import json
from copy import deepcopy

import pytest
import yaml

from ckk.pack_loader import content_hash


@pytest.fixture
def record():
    quote = "测试夹具中的指标范围和处置文本。"
    return {
        "entry_id": "CKP-TEST-HDP-0001", "pack_id": "fixture", "version": "0.1.0",
        "clinical_topic": "fixture_topic", "knowledge_level": "L1", "knowledge_type": "criteria",
        "status": "published",
        "source": {
            "source_id": "fixture-a", "title": "Synthetic unit test fixture", "organization": "Fixture",
            "authority_tier": "national_guideline", "priority_rank": 2, "evidence_grade": None,
            "recommendation_strength": None, "publish_date": "2025-04-01", "effective_date": "2025-04-01",
            "review_due_date": "2027-04-01",
            "anchor": {"doc_file": "unit-test.txt", "section_path": "fixture", "page": None,
                       "span_start": 0, "span_end": len(quote), "verbatim_quote": quote,
                       "quote_sha256": hashlib.sha256(quote.encode("utf-8")).hexdigest()},
        },
        "applicability": {
            "specialty": "obstetrics", "gestational_weeks_min": 28, "gestational_weeks_max": 40,
            "stages": ["trimester_3"], "target_population": "测试人群", "exclusion_conditions": [],
        },
        "structured_logic": {
            "conditions": [{"metric": "SBP", "standard_code": "LOINC:8480-6",
                            "operator": ">=", "value": 160, "unit": "mmHg"}],
            "condition_combinator": "AND", "is_red_flag": False, "deterministic_rule_id": None,
            "recommended_actions": [{"action_text": "对照测试阈值", "action_type": "monitor",
                                     "standard_code": None, "dosage_spec": None}],
            "contraindications": [],
        },
        "dual_expression": {
            "clinician_layer": "测试指标达到阈值时触发记录。",
            "patient_layer": {"summary": "这是测试表达。", "action_guide": "请记录测试数值。",
                              "red_flag_prompts": [], "prohibited_actions": [], "safety_disclaimer": ""},
        },
        "graph_relations": [{"subject_code": "ICD-10:O14", "subject_name": "测试主题",
                             "predicate": "REQUIRES_MONITORING", "object_code": "LOINC:8480-6",
                             "object_name": "测试指标"}],
        "conflict_group_id": None,
        "governance": {"extractor_version": "test", "reviews": []},
    }


@pytest.fixture
def write_pack(tmp_path):
    def create(record_set, *, name="pack", rules=None, changes=None):
        directory = tmp_path / name
        (directory / "entries").mkdir(parents=True)
        (directory / "rules").mkdir()
        rows = [deepcopy(record) for record in record_set]
        (directory / "entries/recommendations.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        (directory / "rules/triggers_redflags.json").write_text(
            json.dumps(rules or [], ensure_ascii=False), encoding="utf-8")
        manifest = {
            "pack_id": "fixture", "name": "Fixture", "version": "0.1.0",
            "specialty": "obstetrics", "description": "Synthetic contract test",
            "created_at": "2026-12-30T00:00:00Z", "knowledge_cutoff_date": "2026-12-30",
            "entry_counts_by_level": {"L1": len(rows)}, "terminology_versions": {},
            "content_sha256": content_hash(directory),
        }
        manifest.update(changes or {})
        (directory / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
        return directory
    return create
