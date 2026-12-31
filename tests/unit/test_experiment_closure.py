import json
from copy import deepcopy
from datetime import date

import pytest

from benchmarks.metrics.summarize import clinical_metrics, measure, scalar
from benchmarks.runners.common import case_patient_facts
from ckk.mcp_server import EntailmentBatch, Kernel
from ckk.models import KnowledgeEntry
from ckk.pack_loader import canonical
from ckk.retriever import Retriever
from ckk.verifier import verify_response


def load(record):
    return KnowledgeEntry.model_validate_json(canonical(record))


def test_treatment_edge_links_a_disease_to_first_line_evidence(record):
    alternative = deepcopy(record)
    alternative["entry_id"] = "CKP-TEST-HDP-0002"
    disease_code = "ICD-10:O72"
    record["graph_relations"] = [{
        "subject_code": disease_code, "subject_name": "测试疾病",
        "predicate": "CONTRAINDICATES", "object_code": "ATC:G02AB01", "object_name": "测试禁忌药",
    }]
    alternative["graph_relations"] = [{
        "subject_code": disease_code, "subject_name": "测试疾病",
        "predicate": "TREATED_BY", "object_code": "ATC:H01BB02", "object_name": "测试一线药",
    }]
    alternative["source"]["priority_rank"] = 3
    index = Retriever([load(record), load(alternative)], {}, date(2026, 12, 30))
    selected = index.retrieve("测试禁忌药", top_k=1)
    assert [hit.entry.entry_id for hit in selected.entries] == [record["entry_id"], alternative["entry_id"]]
    assert [hit.retrieved_via for hit in selected.entries] == ["rrf", "graph"]
    assert len(index.retrieve("测试禁忌药", top_k=1, graph_hops=False).entries) == 1


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize(("measurement", "expected"), [(165, "ENTAILED"), (155, "CONTRADICTED")])
def test_case_facts_support_correct_threshold_comparisons(record, batch, measurement, expected):
    record["dual_expression"]["clinician_layer"] = "收缩压达到160 mmHg时触发记录。"
    entry = load(record)
    evidence = Retriever([entry], {}, date(2026, 12, 30)).retrieve("收缩压达到阈值")
    case = {
        "patient_context": {"gestational_weeks": 32, "patient_metrics": {"SBP": measurement},
                            "history": ["测试既往史"]},
        "gold_entry_ids": ["reference-only"],
        "required_clinical_points": ["review-only"],
    }

    class Judge:
        def structured(self, messages, schema, *, role):
            assert role == "judge"
            payload = json.loads(messages[1]["content"])
            facts = payload["known_patient_facts"]
            assert facts == case["patient_context"]
            assert "正确比较属于 ENTAILED" in messages[0]["content"]
            assert "reference-only" not in messages[1]["content"]
            assert "review-only" not in messages[1]["content"]
            if schema is EntailmentBatch:
                threshold = next(iter(payload["entries"].values()))["structured_logic"]["conditions"][0]["value"]
            else:
                threshold = payload["references"][0]["clinical_logic"]["conditions"][0]["value"]
            verdict = "ENTAILED" if facts["patient_metrics"]["SBP"] >= threshold else "CONTRADICTED"
            return (schema(verdicts=[verdict]) if schema is EntailmentBatch else schema(verdict=verdict)), None

    kernel = Kernel([])
    kernel.client = Judge()
    judge = {"judge_batch": kernel.judge_entailment_batch} if batch else {"judge": kernel.judge_entailment}
    decision = verify_response(
        f"该患者收缩压 {measurement} mmHg 已达到指南界值 [{entry.entry_id}]。",
        evidence, patient_context=case_patient_facts(case), **judge,
    )
    assert decision.claim_verdicts[0].verdict == expected
    assert decision.passed == (expected == "ENTAILED")


def test_recall_at_five_counts_visible_conflict_alternatives_once():
    def hit(primary, alternates=()):
        return {"entry": {"entry_id": primary},
                "conflicting_alternatives": [{"entry_id": item} for item in alternates]}

    row = {
        "question_id": "fixture",
        "input": {"gold_entry_ids": ["picked", "folded", "outside"], "should_abstain": False,
                  "is_red_flag_case": False, "has_contraindication_trap": False, "conflict_group_id": None},
        "grade": {"abstained": False, "forbidden_claims_present": [], "forbidden_regex_hits": [],
                  "required_points_met": [True], "claims": [], "applicable_ids": [], "citations": [],
                  "citation_ids": []},
        "final_action": "PASS", "ranked_entry_ids": ["picked", "second", "third", "fourth", "fifth"],
        "retrieval": {"entries": [
            hit("picked", ["folded"]), hit("second", ["folded"]), hit("third"),
            hit("fourth"), hit("fifth"), hit("sixth", ["outside"]),
        ]},
        "latency_s": 1, "total_tokens": 1, "verification": [],
    }
    assert clinical_metrics([row])["Evidence_Recall@5"].estimate()[0] == pytest.approx(2 / 3)
    row["retrieval"] = [{"entry_ids": ["picked"]}]
    assert clinical_metrics([row])["Evidence_Recall@5"].estimate()[0] == pytest.approx(1 / 3)


def test_paired_table_distinguishes_no_pairs_from_a_nonsignificant_result():
    observations = scalar({"one": 1}, binary=True)
    scores = measure("comparison", "all", {"defined": observations},
                     full={"defined": observations, "unavailable": observations})
    assert [(row["metric"], row["p_value"], row["paired_n"]) for row in scores] == [
        ("defined", "1", 1), ("unavailable", "NA", 0),
    ]
