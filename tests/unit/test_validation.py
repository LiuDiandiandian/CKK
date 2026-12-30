from copy import deepcopy

import pytest

from ckk.validator import validate_entries, validate_pack


@pytest.mark.parametrize(("path", "value", "code"), [
    (("unexpected_field",), 42, "ERR_SCHEMA"),
    (("status",), "invented", "ERR_SCHEMA"),
    (("structured_logic", "is_red_flag"), True, "ERR_DUAL_REVIEW_REQUIRED"),
    (("structured_logic", "is_red_flag"), True, "ERR_PATIENT_REDFLAG_MISSING"),
    (("source", "anchor", "verbatim_quote"), "tampered", "ERR_SOURCE_ANCHOR"),
    (("source", "review_due_date"), "2000-01-01", "ERR_SOURCE_DATES"),
    (("structured_logic", "conditions", 0, "unit"), "mmol/L", "ERR_METRIC_UNIT_OR_BOUND"),
    (("structured_logic", "conditions", 0, "value"), 16.0, "ERR_METRIC_UNIT_OR_BOUND"),
    (("applicability", "gestational_weeks_max"), 21, "ERR_METRIC_UNIT_OR_BOUND"),
    (("applicability", "stages"), ["trimester_1"], "ERR_SHACL"),
    (("graph_relations", 0, "object_code"), "bad code", "ERR_SHACL"),
    (("knowledge_level",), "L5", "ERR_SHACL"),
])
def test_bad_entry(record, path, value, code):
    cursor = record
    for component in path[:-1]:
        cursor = cursor[component]
    cursor[path[-1]] = value
    assert code in {error.code for error in validate_entries([record], strict=True).errors}


def test_positive(record):
    assert validate_entries([record], strict=True).passed


def test_compatible_glucose_unit(record):
    condition = record["structured_logic"]["conditions"][0]
    condition.update(metric="fasting_glucose", standard_code="LOINC:1558-6", unit="mg/dL", value=95)
    report = validate_entries([record])
    assert report.passed
    assert [warning.code for warning in report.warnings] == ["WARN_UNIT_CONVERTED"]


def test_disjoint_atc(record):
    logic = record["structured_logic"]
    logic["recommended_actions"][0]["standard_code"] = "ATC:C09AA01"
    logic["contraindications"] = [
        {"item_name": "测试药物", "standard_code": "ATC:C09", "severity": "absolute", "reason": "测试"},
    ]
    record["dual_expression"]["patient_layer"]["prohibited_actions"] = ["测试禁用提示"]
    report = validate_entries([record])
    assert "ERR_SHACL" in {error.code for error in report.errors}


def test_cross_entry_atc_disjoint(record):
    other = deepcopy(record)
    other["entry_id"] = "CKP-TEST-HDP-0002"
    record["structured_logic"]["recommended_actions"][0]["standard_code"] = "ATC:C09AA01"
    other["structured_logic"]["contraindications"] = [
        {"item_name": "测试药物", "standard_code": "ATC:C09", "severity": "absolute", "reason": "测试"},
    ]
    other["dual_expression"]["patient_layer"]["prohibited_actions"] = ["测试禁用提示"]
    assert "ERR_SHACL" in {error.code for error in validate_entries([record, other]).errors}


def test_duplicate_and_review(record):
    record["structured_logic"]["is_red_flag"] = True
    record["dual_expression"]["patient_layer"]["red_flag_prompts"] = ["测试急诊提示"]
    approval = {
        "reviewer_id": "unit-doctor", "role": "test", "decision": "approved",
        "modified_fields": [], "review_duration_sec": 1, "timestamp": "2026-12-30T00:00:00Z",
    }
    record["governance"]["reviews"] = [approval, dict(approval)]
    errors = validate_entries([record, record]).errors
    assert {"ERR_DUAL_REVIEW_REQUIRED", "ERR_DUPLICATE_ENTRY"} <= {item.code for item in errors}
    record["governance"]["reviews"][1]["reviewer_id"] = "other-test-doctor"
    assert validate_entries([record]).passed


def test_conflict_and_expiry(record):
    other = deepcopy(record)
    other["entry_id"] = "CKP-TEST-HDP-0002"
    other["source"].update(source_id="fixture-b", review_due_date="2026-01-01")
    other["structured_logic"]["conditions"][0]["value"] = 150
    report = validate_entries([record, other])
    assert report.passed
    assert {issue.code for issue in report.warnings} == {"WARN_STALE_ENTRY", "WARN_UNREGISTERED_CONFLICT"}
    assert not validate_entries([record, other], strict=True).passed
    for entry in (record, other):
        entry["conflict_group_id"] = "CG-FIXTURE"
    assert validate_entries([record, other], strict=True, conflicts={"CG-FIXTURE": "说明"}).passed


@pytest.mark.parametrize(("changes", "error_code"), [
    ({"entry_counts_by_level": {}}, "ERR_ENTRY_COUNTS"),
    ({"content_sha256": "0" * 64}, "ERR_CONTENT_HASH"),
    ({"pack_id": "unrelated"}, "ERR_PACK_ID"),
    ({"created_at": "invalid"}, "ERR_PACK_FORMAT"),
])
def test_pack_integrity(record, write_pack, changes, error_code):
    directory = write_pack([record], changes=changes)
    assert error_code in {error.code for error in validate_pack(directory).errors}


def test_invalid_rule(record, write_pack):
    record["structured_logic"]["deterministic_rule_id"] = "TEST"
    rules = [{"rule_id": "TEST", "entry_id": record["entry_id"], "logic": {"made_up": [1, 2]}}]
    assert "ERR_RULE" in {error.code for error in validate_pack(write_pack([record], rules=rules)).errors}
