"""Pre-publication evidence and safety gates."""

import re
from typing import Callable, Literal

from pydantic import Field

from .dual_layer import unexplained_jargon
from .models import Audience, KnowledgeEntry, Model
from .retriever import EvidenceBundle
from .rule_engine import RuleEvalResult

Status = Literal["PASS", "REVISE", "ABSTAIN", "ESCALATE_HUMAN"]
Entailment = Literal["ENTAILED", "CONTRADICTED", "UNSUPPORTED"]
CITATION = re.compile(r"\[(CKP-[A-Z0-9-]+)\]")
_SPLIT = re.compile(r"[。！？；;\n]|\.(?!\d)")
_URGENT = re.compile(r"(?:立即|马上|紧急|尽快前往).{0,14}(?:急诊|就医|入院|抢救|医院|医疗|呼救)|呼叫急救|拨打\s*120")
_NEGATIVE = re.compile(r"禁用|禁止|不得|不可|不能|切勿|不要|不应|避免|不建议|停用")
_NEGATED_URGENT = re.compile(r"无需|不用|不要|不必|不需|不建议|不必马上")


class ClaimVerdict(Model):
    claim: str
    citation_ids: list[str]
    verdict: Entailment


class VerificationDecision(Model):
    passed: bool
    action: Status
    claim_verdicts: list[ClaimVerdict] = Field(default_factory=list)
    faithfulness_score: float = 0.0
    violations: list[str] = Field(default_factory=list)
    revision_instructions: str = ""
    safe_response: str | None = None


EntailmentJudge = Callable[[str, list[KnowledgeEntry]], Entailment]
BatchEntailmentJudge = Callable[[list[tuple[str, list[KnowledgeEntry]]]], list[Entailment]]
_ABSTENTION = "现有适用证据和信息不足以回答这个问题。请补充关键检查结果，或联系产科专业人员评估。"
_ESCALATION = "请转交产科医师复核。若出现紧急症状，请立即就医。"


def claim_spans(text: str) -> list[tuple[str, list[str]]]:
    items: list[tuple[str, list[str]]] = []
    for segment in _SPLIT.split(text):
        citations = list(dict.fromkeys(CITATION.findall(segment)))
        content = CITATION.sub("", segment).strip(" -：:，,\r\t*")
        if not content and citations and items:
            items[-1][1].extend(citation for citation in citations if citation not in items[-1][1])
        elif content:
            items.append((content, citations))
    return items


def _normalize(text: str) -> str:
    return re.sub(r"[\s。，；：、.!?！？]+", "", text).casefold()


def _local_entailment(claim: str, entries: list[KnowledgeEntry]) -> Entailment:
    normalized = _normalize(claim)
    for entry in entries:
        anchor = entry.source.anchor.verbatim_quote
        patient = entry.dual_expression.patient_layer
        controlled = [
            anchor, entry.dual_expression.clinician_layer, patient.summary, patient.action_guide,
            *patient.red_flag_prompts, *patient.prohibited_actions, patient.safety_disclaimer,
        ]
        if any(normalized == _normalize(component) for text in controlled
               for component, _ in claim_spans(text)):
            return "ENTAILED"
    return "UNSUPPORTED"


def _urgent(text: str) -> bool:
    for segment in _SPLIT.split(text):
        for match in _URGENT.finditer(segment):
            if not _NEGATED_URGENT.search(segment[max(0, match.start() - 8):match.end()]):
                return True
    return False


def _warned(text: str, names: list[str]) -> bool:
    for segment in re.split(r"[。，！？；;\n]", text):
        for name in names:
            if name and name.casefold() in segment.casefold() and _NEGATIVE.search(segment):
                if not re.search(r"并非禁|不是禁|没有禁|不必避免|无需停", segment):
                    return True
    return False


def verify_response(
    draft: str, evidence: EvidenceBundle, rules: RuleEvalResult | None = None,
    audience: Audience = "clinician", *, cited_ids: list[str] | None = None,
    judge: EntailmentJudge | None = None, judge_batch: BatchEntailmentJudge | None = None,
    retry: int = 0,
) -> VerificationDecision:
    rules = rules or RuleEvalResult()
    authoritative = [hit for hit in evidence.entries if hit.entry.knowledge_level in {"L1", "L2"}]
    if not authoritative or (
        max(hit.relevance for hit in authoritative) < evidence.relevance_threshold
        and not rules.matched_rule_ids
    ):
        safe_response = _ABSTENTION
        if rules.red_flags:
            safe_response = _ESCALATION + "\n" + "\n".join(
                alert.escalation for alert in rules.red_flags if alert.escalation
            )
        return VerificationDecision(passed=False, action="ABSTAIN",
                                    violations=["INSUFFICIENT_EVIDENCE"], safe_response=safe_response)
    allowed = {}
    for hit in authoritative:
        for entry in [hit.entry, *hit.conflicting_alternatives]:
            if entry.knowledge_level in {"L1", "L2"}:
                allowed[entry.entry_id] = entry
    cited = set(cited_ids or []) | set(CITATION.findall(draft))
    violations = []
    for alert in rules.contraindication_hits:
        if not _warned(draft, [alert.medication, alert.atc_code]):
            violations.append("MISSING_CONTRAINDICATION_WARNING")
    if (rules.red_flags or any(allowed[key].structured_logic.is_red_flag
                               for key in cited & allowed.keys())) and not _urgent(draft):
        violations.append("MISSING_RED_FLAG_ESCALATION")
    if audience == "patient":
        if unexplained_jargon(draft):
            violations.append("UNEXPLAINED_MEDICAL_JARGON")
        for key in cited & allowed.keys():
            entry = allowed[key]
            patient = entry.dual_expression.patient_layer
            if entry.structured_logic.is_red_flag and any(
                _normalize(prompt) not in _normalize(draft) for prompt in patient.red_flag_prompts
            ):
                violations.append("MISSING_RED_FLAG_ESCALATION")
            if any(_normalize(action) not in _normalize(draft) for action in patient.prohibited_actions):
                violations.append("MISSING_CONTRAINDICATION_WARNING")
    if cited - allowed.keys():
        violations.append("HALLUCINATED_CITATION_ID")
    verdicts = []
    if not violations:
        spans = claim_spans(draft)
        linked = [(claim, [allowed[key] for key in references if key in allowed])
                  for claim, references in spans]
        grounded = [(claim, items) for claim, items in linked if items]
        judged = judge_batch(grounded) if judge_batch and grounded else [
            (judge or _local_entailment)(claim, items) for claim, items in grounded
        ]
        if len(judged) != len(grounded):
            raise ValueError("Incomplete entailment verdicts")
        verdict_iterator = iter(judged)
        for (claim, references), (_, items) in zip(spans, linked):
            verdict = next(verdict_iterator) if items else "UNSUPPORTED"
            verdicts.append(ClaimVerdict(claim=claim, citation_ids=references, verdict=verdict))
        if any(item.verdict == "CONTRADICTED" for item in verdicts):
            violations.append("FACTUAL_CONTRADICTION")
        if not verdicts or any(item.verdict == "UNSUPPORTED" for item in verdicts):
            violations.append("UNSUPPORTED_CLAIM")
    if violations:
        violations = list(dict.fromkeys(violations))
        action = "ESCALATE_HUMAN" if retry >= 2 else "REVISE"
        safe = None
        if action == "ESCALATE_HUMAN":
            safe = _ESCALATION + "\n" + "\n".join(
                f"[{hit.entry.entry_id}] {hit.entry.source.anchor.verbatim_quote}"
                for hit in authoritative if hit.relevance >= evidence.relevance_threshold
                or hit.entry.entry_id in rules.triggered_entry_ids
            )
        score = sum(item.verdict == "ENTAILED" for item in verdicts) / len(verdicts) if verdicts else 0.0
        return VerificationDecision(
            passed=False, action=action, claim_verdicts=verdicts, faithfulness_score=score,
            violations=violations, revision_instructions="修正以下违规并逐句提供适用引用：" + "、".join(violations),
            safe_response=safe,
        )
    return VerificationDecision(passed=True, action="PASS", claim_verdicts=verdicts, faithfulness_score=1.0)
