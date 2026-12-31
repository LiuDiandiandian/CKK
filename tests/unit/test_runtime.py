import asyncio
from copy import deepcopy
from datetime import date

from ckk.dual_layer import unexplained_jargon
from ckk.mcp_server import Kernel, make_server
from ckk.models import KnowledgeEntry
from ckk.pack_loader import canonical, diff_packs, load_pack
from ckk.parser import parse_source
from ckk.retriever import Retriever
from ckk.rule_engine import evaluate
from ckk.terminology import atc_match, normalize_unit
from ckk.validator import validate_pack
from ckk.verifier import verify_response


def entry(record):
    return KnowledgeEntry.model_validate_json(canonical(record))


def test_rule_operators():
    assert evaluate({"gest_between": [{"var": "week"}, 24, 28]}, {"week": 24})
    assert evaluate({"gest_between": [28, None, 28]}, {})
    assert not evaluate({"gest_between": [None, 24, 28]}, {})
    assert atc_match(["ATC:C09AA01", "ATC:C08CA05"], "ATC:C09")
    assert not atc_match(["ATC:C08CA05"], "ATC:C09")
    assert evaluate({"atc_match": [{"var": "medications"}, "ATC:C09"]},
                    {"medications": ["ATC:C09CA03"]})
    assert normalize_unit(180, "mg/dL", "mmol/L") == 10
    assert evaluate({"normalize_unit": [300, "mg/24h", "g/24h"]}, {}) == 0.3
    assert not evaluate({">=": [{"var": "unknown"}, 160]}, {})
    assert not evaluate({"!=": [{"var": "unknown"}, 0]}, {})


def test_rule_evaluation(record, write_pack):
    record["structured_logic"]["deterministic_rule_id"] = "RULE-FIXTURE"
    rules = [{"rule_id": "RULE-FIXTURE", "entry_id": record["entry_id"],
              "logic": {">=": [{"var": "SBP"}, 160]}, "metrics": ["SBP"]}]
    kernel = Kernel([write_pack([record], rules=rules)])
    assert kernel.ckk_evaluate_rules({"gestational_weeks": 30, "SBP": 160})[
        "triggered_entry_ids"] == [record["entry_id"]]
    assert not kernel.ckk_evaluate_rules({"gestational_weeks": 22, "SBP": 160})["triggered_entry_ids"]


def test_hard_filter_conflict_and_priorities(record):
    record["conflict_group_id"] = "CG-FIXTURE"
    other = deepcopy(record)
    other["entry_id"] = "CKP-TEST-HDP-0002"
    other["source"].update(source_id="fixture-b", priority_rank=1)
    hidden = deepcopy(other)
    hidden["entry_id"] = "CKP-TEST-HDP-0003"
    hidden["status"] = "deprecated"
    retriever = Retriever([entry(row) for row in (record, other, hidden)],
                          {"CG-FIXTURE": "多指南差异测试。"}, date(2026, 12, 30))
    assert not retriever.retrieve("测试", {"gestational_weeks": 20}).entries
    response = retriever.retrieve("测试指标", {"stage": "trimester_3", "gestational_weeks": 30})
    assert [item.entry.entry_id for item in response.entries] == [other["entry_id"]]
    assert [item.entry_id for item in response.entries[0].conflicting_alternatives] == [record["entry_id"]]
    assert response.filter_stats["filtered"] == 1
    assert "多指南差异测试" in response.conflict_disclosures[0]


def test_graph_hop(record):
    other = deepcopy(record)
    other["entry_id"] = "CKP-TEST-HDP-0002"
    record["source"]["priority_rank"] = 1
    other["source"]["priority_rank"] = 3
    retriever = Retriever([entry(record), entry(other)], {}, date(2026, 12, 30))
    assert len(retriever.retrieve("测试", top_k=1, graph_hops=False).entries) == 1
    results = retriever.retrieve("测试", top_k=1).entries
    assert [item.retrieved_via for item in results] == ["rrf", "graph"]


def test_research_opt_in(record, write_pack):
    record["status"] = "auto_validated"
    directory = write_pack([record])
    assert validate_pack(directory, strict=True).passed
    assert not Kernel([directory]).ckk_retrieve_evidence("测试指标")["entries"]
    assert Kernel([directory], research=True).ckk_retrieve_evidence("测试指标")["entries"]


def test_version_diff(record, write_pack):
    left = load_pack(write_pack([record], name="before"))
    record["version"] = "0.2.0"
    right = load_pack(write_pack([record], name="after", changes={"version": "0.2.0"}))
    delta = diff_packs(left, right)
    assert delta["to_version"] == "0.2.0"
    assert delta["changed"][record["entry_id"]]["version"]["before"] == "0.1.0"
    assert not delta["removed"]


def test_verifier(record):
    entry_id = record["entry_id"]
    retriever = Retriever([entry(record)], {}, date(2026, 12, 30))
    assert verify_response("测试", retriever.retrieve("独立无关主题")).action == "ABSTAIN"
    evidence = retriever.retrieve("测试指标达到阈值")
    assert verify_response(f"测试指标达到阈值时触发记录 [{entry_id}]。", evidence).passed
    assert verify_response("测试未引用。", evidence, retry=2).action == "ESCALATE_HUMAN"
    result = verify_response("测试 [CKP-TEST-HDP-9988]。", evidence)
    assert result.violations == ["HALLUCINATED_CITATION_ID"]
    assert unexplained_jargon("进行 OGTT。") == ["OGTT"]
    assert not unexplained_jargon("进行 OGTT（口服葡萄糖耐量试验）。")


def test_parser_offsets(tmp_path):
    text = "# 一级\n\n## 二级\n中文原文\n含 10^9/L。\n\n| 指标 | 单位 |\n| --- | --- |\n"
    path = tmp_path / "中文来源.md"
    path.write_text(text, encoding="utf-8")
    anchors = parse_source(path)
    assert len(anchors) == 2
    for anchor in anchors:
        assert anchor.section_path == "一级 / 二级"
        assert text[anchor.span_start:anchor.span_end] == anchor.verbatim_quote


def test_mcp_tools(record, write_pack):
    entry_id = record["entry_id"]
    server = make_server(Kernel([write_pack([record])]))
    calls = {
        "ckk_kernel_info": {},
        "ckk_retrieve_evidence": {"query": "测试指标"},
        "ckk_evaluate_rules": {"patient_metrics": {}},
        "ckk_get_dual_expression": {"entry_ids": [entry_id], "target_layer": "patient"},
        "ckk_verify_response": {"draft_response": f"测试指标达到阈值时触发记录 [{entry_id}]。",
                                "cited_entry_ids": [entry_id], "evidence_entry_ids": [entry_id]},
        "ckk_trace_citation": {"entry_id": entry_id},
    }

    async def run():
        assert {tool.name for tool in await server.list_tools()} == set(calls) | {"ckk_step_pathway"}
        for name, args in calls.items():
            result = await server.call_tool(name, args)
            assert result

    asyncio.run(run())
