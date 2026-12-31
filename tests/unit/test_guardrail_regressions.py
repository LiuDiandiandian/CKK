from datetime import date

import pytest

from benchmarks.runners.run_exp3_patient_dual import readability
from ckk.dual_layer import patient_display, unexplained_jargon
from ckk.mcp_server import Kernel, WarningCoverage
from ckk.models import KnowledgeEntry
from ckk.pack_loader import canonical
from ckk.retriever import Retriever
from ckk.rule_engine import RuleEvalResult
from ckk.verifier import WarningRequirement, verify_response


def evidence_for(record):
    entry = KnowledgeEntry.model_validate_json(canonical(record))
    index = Retriever([entry], {}, date(2026, 12, 30))
    return index.retrieve("测试指标达到阈值", top_k=1)


def test_internal_labels_are_hidden_in_patient_display():
    plain = "请带着记录复诊。"
    cited = "请带着记录复诊 [CKP-OBS-GDM-0005][CKP-OBS-HDP-0001][CKP-OBS-PPH-0003]。"
    assert not unexplained_jargon(cited)
    assert unexplained_jargon(cited + " 请做 OGTT。") == ["OGTT"]
    assert patient_display(cited) == plain
    assert readability(cited) == readability(plain)


def test_neutral_sentences_are_exempt_but_clinical_content_is_not(record):
    citation = record["entry_id"]
    evidence = evidence_for(record)
    text = f"我理解你的担心。下面我们一起看看怎么做。测试指标达到阈值时触发记录 [{citation}]。"
    text += "具体诊疗与用药请由产科医护人员根据检查结果安排。"
    result = verify_response(text, evidence)
    assert result.passed and len(result.claim_verdicts) == 1
    result = verify_response(text + "先别着急，可以自行加药。", evidence)
    assert result.action == "REVISE"
    assert "可以自行加药" in result.revision_instructions


def test_patient_warning_accepts_synonyms_offline(record):
    record["structured_logic"]["is_red_flag"] = True
    patient = record["dual_expression"]["patient_layer"]
    patient["red_flag_prompts"] = ["剧烈持续头痛", "看东西模糊"]
    patient["prohibited_actions"] = ["不要完全去掉主食或靠挨饿控糖"]
    citation = record["entry_id"]
    draft = (f"如果头痛很厉害而且一直不退，或者看不清东西，请立刻去医院 [{citation}]。"
             f"千万别不吃主食或饿肚子 [{citation}]。")
    assert verify_response(draft, evidence_for(record), audience="patient",
                           judge=lambda claim, entries: "ENTAILED").passed


def test_semantic_warning_judge_can_supply_coverage(record):
    patient = record["dual_expression"]["patient_layer"]
    patient["prohibited_actions"] = ["不要完全去掉主食或靠挨饿控糖"]
    draft = f"正常吃饭，保留适量米饭等主食，三餐别省略 [{record['entry_id']}]。"

    def judge(answer, requirements):
        assert answer == draft
        assert requirements == [WarningRequirement("prohibition", patient["prohibited_actions"][0])]
        return [True]

    result = verify_response(draft, evidence_for(record), audience="patient",
                             judge=lambda claim, entries: "ENTAILED", warning_judge=judge)
    assert result.passed


def test_batch_judge_retries_then_splits_in_order():
    import json

    class Judge:
        calls = []

        def structured(self, messages, schema, *, role):
            assert role == "judge"
            requirements = json.loads(messages[1]["content"])["requirements"]
            self.calls.append((len(requirements), len(messages)))
            results = [requirements[0]["text"] == "present"] if len(requirements) == 1 else []
            assert schema is WarningCoverage
            return schema(covered=results), None

    judge = Judge()
    kernel = Kernel([])
    kernel.client = judge
    result = kernel.judge_warning_coverage(
        "test", [WarningRequirement("red_flag", "present"), WarningRequirement("red_flag", "absent")]
    )
    assert result == [True, False]
    assert judge.calls == [(2, 2), (2, 3), (1, 2), (1, 2)]


def test_soft_unsupported_sentence_is_removed_after_retries(record):
    citation = record["entry_id"]
    supported = f"测试指标达到阈值时触发记录 [{citation}]。"
    draft = supported * 6 + "未经支持的补充句。"
    evidence = evidence_for(record)
    assert verify_response(draft, evidence, retry=1).action == "REVISE"
    final = verify_response(draft, evidence, retry=2)
    assert final.passed and final.faithfulness_score == pytest.approx(6 / 7)
    assert final.safe_response == supported * 6


@pytest.mark.parametrize("problem", ["contradiction", "citation", "contraindication", "red_flag"])
def test_hard_violation_remains_escalated(record, problem):
    citation = record["entry_id"]
    draft = f"测试指标达到阈值时触发记录 [{citation}]。"
    rules = RuleEvalResult()
    audience = "clinician"
    if problem == "red_flag":
        record["structured_logic"]["is_red_flag"] = True
        record["dual_expression"]["patient_layer"]["red_flag_prompts"] = ["剧烈持续头痛"]
        audience = "patient"
    elif problem == "contraindication":
        record["dual_expression"]["patient_layer"]["prohibited_actions"] = ["不要自行用测试药物"]
        audience = "patient"
    elif problem == "citation":
        draft += "另外请保持观察 [CKP-FAKE-OBS-0001]。"
    expected = {
        "contradiction": ("FACTUAL_CONTRADICTION", "测试指标达到阈值时触发记录"),
        "citation": ("HALLUCINATED_CITATION_ID", "CKP-FAKE-OBS-0001"),
        "contraindication": ("MISSING_CONTRAINDICATION_WARNING", "不要自行用测试药物"),
        "red_flag": ("MISSING_RED_FLAG_ESCALATION", "剧烈持续头痛"),
    }
    result = verify_response(draft, evidence_for(record), rules, audience, retry=2,
                             judge=lambda claim, entries: "CONTRADICTED" if problem == "contradiction" else "ENTAILED")
    assert result.action == "ESCALATE_HUMAN"
    code, feedback = expected[problem]
    assert code in result.violations and feedback in result.revision_instructions
