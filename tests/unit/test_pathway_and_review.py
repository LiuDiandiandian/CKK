import asyncio
import csv
import json
from copy import deepcopy

import pytest
import yaml
from typer.testing import CliRunner

from ckk.cli import app
from ckk.mcp_server import Kernel, make_server
from ckk.pack_loader import canonical, content_hash, load_pack, read_data
from ckk.review_workflow import export_review_sheet, import_review_sheet, review_statistics
from ckk.validator import validate_pack


def signature(reviewer, role="obstetrician"):
    return {
        "reviewer_id": reviewer, "role": role, "decision": "approved", "modified_fields": [],
        "review_duration_sec": 1, "timestamp": "2026-12-30T00:00:00Z",
    }


def node(key, kind, entries=(), rule=None, checks=(), window=None):
    return {"node_id": key, "title": f"测试节点 {key}", "node_type": kind, "entry_ids": list(entries),
            "rule_id": rule, "time_window_min": window, "required_checks": list(checks)}


def edge(source, target, when=None, priority=0):
    return {"from_node_id": source, "to_node_id": target, "condition_logic": when, "priority": priority}


def pathway(record, *, status="published"):
    return {
        "pathway_id": "test-path", "pack_id": record["pack_id"], "version": "0.1.0",
        "title": "测试路径", "applicability": deepcopy(record["applicability"]), "status": status,
        "start_node_id": "start", "nodes": [node("start", "start"), node("end", "terminal")],
        "transitions": [edge("start", "end")],
        "governance": {"extractor_version": "test", "reviews": (
            [signature("one"), signature("two")] if status == "published" else [])},
    }


def write_path(directory, definition, suffix=".yaml"):
    folder = directory / "pathways"
    folder.mkdir(exist_ok=True)
    path = folder / f"fixture{suffix}"
    path.write_text(canonical(definition) if suffix == ".json"
                    else yaml.safe_dump(definition, allow_unicode=True), encoding="utf-8")
    manifest_path = directory / "manifest.yaml"
    manifest = read_data(manifest_path)
    manifest["content_sha256"] = content_hash(directory)
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return path


def test_pathway_routes_checks_timing_and_mcp(record, write_pack):
    record["governance"]["reviews"] = [signature("one")]
    record["structured_logic"]["deterministic_rule_id"] = "check-vitals"
    directory = write_pack([record], rules=[{
        "rule_id": "check-vitals", "entry_id": record["entry_id"], "logic": {">=": [{"var": "SBP"}, 160]},
    }])
    definition = pathway(record)
    definition["nodes"] = [
        node("start", "monitor_wait", checks=["vitals"], window=15),
        node("escalate", "escalate", [record["entry_id"]], rule="check-vitals"),
        node("early", "action"), node("end", "terminal"),
    ]
    definition["transitions"] = [
        edge("start", "end", priority=9),
        edge("start", "early", {"in": ["vitals", {"var": "completed_actions"}]}, priority=2),
        edge("start", "escalate", {"var": "assess_escalation"}, priority=1),
        edge("early", "end"),
    ]
    write_path(directory, definition, ".json")
    kernel = Kernel([directory])
    awaiting = kernel.ckk_step_pathway("test-path", patient_metrics={"elapsed_min": 14})
    assert awaiting["next_nodes"] == [] and awaiting["pending_checks"] == {"start": ["vitals"]}
    assert awaiting["time_window_alert"]["status"] == "due_soon"
    low = kernel.ckk_step_pathway("test-path", patient_metrics={"SBP": 159, "assess_escalation": True},
                                  completed_actions=["vitals"])
    assert [item["node_id"] for item in low["next_nodes"]] == ["early"]
    result = kernel.ckk_step_pathway("test-path", patient_metrics={"SBP": 165, "elapsed_min": 16,
                                                                 "assess_escalation": True},
                                     completed_actions=["vitals"])
    assert [item["node_id"] for item in result["next_nodes"]] == ["escalate", "early"]
    assert result["time_window_alert"]["status"] == "overdue"
    assert result["escalation_required"] and result["bound_entry_ids"] == [record["entry_id"]]

    async def call():
        server = make_server(kernel)
        assert any(tool.name == "ckk_step_pathway" for tool in await server.list_tools())
        assert await server.call_tool("ckk_step_pathway", {
            "pathway_id": "test-path", "current_node_id": "early",
        })

    asyncio.run(call())
    with pytest.raises(ValueError, match="does not apply"):
        kernel.ckk_step_pathway("test-path", patient_metrics={"gestational_weeks": 24})


def test_pathway_blocks_contraindicated_treatment_and_keeps_default(record, write_pack):
    treatment = deepcopy(record)
    treatment["structured_logic"]["recommended_actions"] = [
        {"action_text": "测试二线药", "action_type": "medicate", "standard_code": "ATC:G02AD04", "dosage_spec": None}
    ]
    treatment["governance"]["reviews"] = [signature("one"), signature("two")]
    contraindication = deepcopy(record)
    contraindication["entry_id"] = "CKP-TEST-HDP-0002"
    contraindication["source"]["source_id"] = "fixture-contraindication"
    contraindication["clinical_topic"] = "fixture_medication_safety"
    contraindication["structured_logic"].update(deterministic_rule_id="asthma-block", contraindications=[
        {"item_name": "测试二线药", "standard_code": "ATC:G02AD04", "severity": "absolute", "reason": "测试禁忌"},
    ])
    contraindication["dual_expression"]["patient_layer"]["prohibited_actions"] = ["不自行用药"]
    contraindication["governance"]["reviews"] = [signature("one"), signature("two")]
    directory = write_pack([treatment, contraindication], rules=[{
        "rule_id": "asthma-block", "entry_id": contraindication["entry_id"], "logic": {
            "and": [{"var": "asthma"}, {"atc_match": [{"var": "proposed_medications"}, "ATC:G02AD04"]}]
        },
    }])
    definition = pathway(record)
    definition["nodes"].append(node("medication", "action", [treatment["entry_id"]]))
    definition["transitions"] += [
        edge("start", "medication", {"var": "consider_treatment"}, priority=-1),
        edge("medication", "end"),
    ]
    write_path(directory, definition)
    kernel = Kernel([directory])
    safe = kernel.ckk_step_pathway("test-path", patient_metrics={"consider_treatment": True, "asthma": False})
    assert safe["next_nodes"][0]["node_id"] == "medication"
    blocked = kernel.ckk_step_pathway("test-path", patient_metrics={"consider_treatment": True, "asthma": True},
                                       proposed_medications=["ATC:G02AD04"])
    assert [item["node_id"] for item in blocked["next_nodes"]] == ["end"]
    assert blocked["contraindication_blocks"][0]["node_id"] == "medication"
    assert blocked["contraindication_blocks"][0]["contraindication"]["entry_id"] == contraindication["entry_id"]
    assert treatment["entry_id"] not in blocked["bound_entry_ids"]


@pytest.mark.parametrize(("problem", "code"), [
    ("duplicate", "ERR_PATHWAY_NODE"), ("dangling", "ERR_PATHWAY_TRANSITION"),
    ("unreachable", "ERR_PATHWAY_UNREACHABLE"), ("cycle", "ERR_PATHWAY_NO_EXIT"),
    ("missing_entry", "ERR_PATHWAY_REFERENCE"), ("missing_rule", "ERR_PATHWAY_REFERENCE"),
    ("expired_status", "ERR_PATHWAY_REFERENCE"), ("bad_logic", "ERR_PATHWAY_TRANSITION"),
    ("machine", "ERR_PATHWAY_DUAL_REVIEW_REQUIRED"), ("same_reviewer", "ERR_PATHWAY_DUAL_REVIEW_REQUIRED"),
])
def test_pathway_static_validation(record, write_pack, problem, code):
    directory = write_pack([record if problem != "expired_status" else {**record, "status": "deprecated"}])
    definition = pathway(record)
    if problem == "duplicate":
        definition["nodes"].append(node("start", "start"))
    elif problem == "dangling":
        definition["transitions"].append(edge("start", "missing"))
    elif problem == "unreachable":
        definition["nodes"].append(node("unreachable", "action"))
    elif problem == "cycle":
        definition["transitions"] = [edge("start", "start")]
    elif problem == "missing_entry":
        definition["nodes"][0]["entry_ids"] = ["CKP-TEST-HDP-9999"]
    elif problem == "missing_rule":
        definition["nodes"][0]["rule_id"] = "unknown"
    elif problem == "expired_status":
        definition["nodes"][0]["entry_ids"] = [record["entry_id"]]
    elif problem == "bad_logic":
        definition["transitions"][0]["condition_logic"] = {"unknown": [1, 2]}
    elif problem == "machine":
        definition["governance"]["reviews"][1]["role"] = " Machine_Reviewer "
    else:
        definition["governance"]["reviews"][1]["reviewer_id"] = " ONE "
    write_path(directory, definition)
    assert code in {item.code for item in validate_pack(directory, strict=True).errors}


def test_pathways_are_hashed_and_unpublished_pathways_are_not_executable(record, write_pack):
    directory = write_pack([record])
    definition = pathway(record, status="auto_validated")
    path = write_path(directory, definition)
    with pytest.raises(ValueError, match="unavailable"):
        Kernel([directory]).ckk_step_pathway("test-path")
    assert Kernel([directory], research=True).ckk_step_pathway("test-path")["next_nodes"]
    definition["title"] = "修改后的标题"
    path.write_text(yaml.safe_dump(definition), encoding="utf-8")
    assert "ERR_CONTENT_HASH" in {err.code for err in validate_pack(directory, strict=True).errors}


def fill(sheet, select, reviewer, decision, *, role="obstetrician", comment="", patch=None, duration=10):
    with sheet.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    for row in rows:
        if row["asset_id"] == select:
            row.update(reviewer_id=reviewer, reviewer_role=role, decision=decision,
                       review_comment=comment, review_duration_sec=str(duration),
                       modified_content=canonical(patch) if patch is not None else "")
    with sheet.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_review_csv_cli_publication_and_kappa(tmp_path, record, write_pack):
    record["status"] = "auto_validated"
    directory = write_pack([record])
    definition = pathway(record, status="auto_validated")
    definition["nodes"][1]["entry_ids"] = [record["entry_id"]]
    write_path(directory, definition)
    manifest_before = load_pack(directory).manifest.content_sha256
    sheet = tmp_path / "审阅.csv"
    cli = CliRunner()
    result = cli.invoke(app, ["review", "export", str(directory), "--out", str(sheet), "--only-pending"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["exported"] == 2
    assert "测试夹具" in sheet.read_text(encoding="utf-8-sig")
    fill(sheet, record["entry_id"], "doctor-a", "modified",
         patch={"dual_expression": {"clinician_layer": "人工修改的临床表达。"}})
    fill(sheet, "test-path", "doctor-a", "approved")
    result = cli.invoke(app, ["review", "import", str(directory), str(sheet)])
    assert result.exit_code == 0, result.output
    first = load_pack(directory)
    assert first.entries[0].status == "published"
    assert first.entries[0].governance.reviews[-1].modified_fields == ["dual_expression.clinician_layer"]
    assert first.pathways[0].status == "first_reviewed"
    assert first.manifest.content_sha256 != manifest_before

    assert export_review_sheet(directory, sheet, only_pending=True) == 1
    fill(sheet, "test-path", "doctor-b", "approved")
    assert import_review_sheet(directory, sheet) == 1
    assert load_pack(directory).pathways[0].status == "published"
    assert Kernel([directory]).ckk_step_pathway("test-path")["next_nodes"][0]["node_id"] == "end"

    export_review_sheet(directory, sheet)
    fill(sheet, record["entry_id"], "doctor-b", "rejected", comment="需核对来源")
    with pytest.raises(ValueError, match="ERR_PATHWAY_REFERENCE"):
        import_review_sheet(directory, sheet)
    assert load_pack(directory).entries[0].status == "published"

    standalone = deepcopy(record)
    standalone["entry_id"] = "CKP-TEST-HDP-0003"
    other = write_pack([standalone], name="agreement")
    write_path(other, pathway(record, status="auto_validated"))
    for reviewer, asset_id, decision, comment in [
        ("doctor-a", standalone["entry_id"], "approved", ""),
        ("doctor-b", standalone["entry_id"], "rejected", "需复核"),
        ("doctor-a", "test-path", "approved", ""),
        ("doctor-b", "test-path", "approved", ""),
    ]:
        export_review_sheet(other, sheet)
        fill(sheet, asset_id, reviewer, decision, comment=comment)
        import_review_sheet(other, sheet)
    stats = cli.invoke(app, ["review", "stats", str(other)])
    assert stats.exit_code == 0, stats.output
    data = json.loads(stats.stdout)
    assert data["approval_rate"] == 0.75 and data["mean_review_duration_sec"] == 10
    assert data["rejection_reasons"] == {"需复核": 1}
    assert data["agreement_by_reviewer_pair"][0]["paired_count"] == 2
    assert data["cohens_kappa"] == pytest.approx(0.0)
    assert review_statistics(directory)["field_modification_rate"] > 0


def test_review_requires_fresh_independent_signature_and_rejects_machine(tmp_path, record, write_pack):
    record["status"] = "auto_validated"
    record["structured_logic"]["is_red_flag"] = True
    record["dual_expression"]["patient_layer"]["red_flag_prompts"] = ["测试提示"]
    directory = write_pack([record])
    sheet = tmp_path / "review.csv"
    for reviewer, role, decision, patch in [
        ("robot", " MACHINE_REVIEWER ", "approved", None),
        ("expert-a", "obstetrician", "approved", None),
        ("expert-b", "obstetrician", "modified", {"clinical_topic": "updated_topic"}),
        ("expert-a", "obstetrician", "approved", None),
    ]:
        export_review_sheet(directory, sheet, only_pending=True)
        fill(sheet, record["entry_id"], reviewer, decision, role=role, patch=patch)
        if reviewer == "robot":
            before = load_pack(directory).manifest.content_sha256
            with pytest.raises(ValueError, match="machine_reviewer"):
                import_review_sheet(directory, sheet)
            assert load_pack(directory).manifest.content_sha256 == before
            continue
        import_review_sheet(directory, sheet)
        current = load_pack(directory).entries[0]
        assert current.status == ("published" if len(current.governance.reviews) == 3 else "first_reviewed")
