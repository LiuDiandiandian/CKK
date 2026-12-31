"""Pre-publication evidence and safety gates."""

import re
from dataclasses import dataclass
from typing import Callable, Literal

from pydantic import Field

from .dual_layer import CITATION, unexplained_jargon
from .models import Audience, KnowledgeEntry, Model
from .retriever import EvidenceBundle
from .rule_engine import RuleEvalResult

Status = Literal["PASS", "REVISE", "ABSTAIN", "ESCALATE_HUMAN"]
Entailment = Literal["ENTAILED", "CONTRADICTED", "UNSUPPORTED"]
_SPLIT = re.compile(r"[。！？；;\n]|\.(?!\d)")
_URGENT = re.compile(r"(?:立即|马上|立刻|即刻|紧急|尽快).{0,16}(?:急诊|就医|入院|抢救|医院|医疗|呼救|呼叫|就诊)|呼叫急救|拨打\s*120")
_NEGATIVE = re.compile(r"禁用|禁止|不得|不可|不能|切勿|不要|不应|避免|不建议|停用|别")
_NEGATED_URGENT = re.compile(r"无需|不用|不要|不必|不需|不建议|不必马上")
_WEAKENED = re.compile(r"并非禁|不是禁|没有禁|不必避免|无需停|并非不能|尽量别|可以少量|仍可(?:服|用)|可以继续")
_NONCLAIMS = (
    re.compile(r"(?:具体)?(?:诊疗|用药|诊疗与用药|诊疗和用药|用药与诊疗|治疗|用药方案)(?:安排|方案)?"
               r"(?:请)?由(?:产科)?(?:医护人员|医生|医师)(?:根据检查结果|现场|结合检查结果)?(?:进行)?(?:评估|安排|决定|制定)"),
    re.compile(r"(?:以上内容|本回答|这些信息)(?:仅供参考)?[，,]?(?:不能|不应|不可以|无法)替代"
               r"(?:医生|医师|专业医疗)(?:面诊|诊疗|建议|评估)"),
    re.compile(r"(?:我)?(?:理解|能理解|知道)(?:您|你)(?:现在|此刻)?(?:的)?(?:担心|焦虑|紧张|害怕|不安|感受)"),
    re.compile(r"(?:(?:请|您|你)?先别(?:着急|慌张)|别(?:着急|紧张)|请保持冷静|先稳住情绪|"
               r"(?:接下来|下面)(?:我们)?(?:一起)?(?:看看|说说|梳理)(?:接下来|下面|下一步)?(?:怎么做|该怎么办|可以做什么)?|"
               r"(?:您好|你好|谢谢|希望这些信息能帮助到您|下一步|建议|处理要点|需要关注的情况))"),
)
_WARNING_ALIASES = (
    (r"剧烈|厉害|很重|严重", "剧烈"),
    (r"一直|迟迟不退|久久不退|不缓解|持续", "持续"),
    (r"脑袋疼|头疼|头痛", "头痛"),
    (r"看东西模糊|视物不清|看不清(?:东西)?|视力模糊|视物模糊|视线模糊|视物不清楚", "视物模糊"),
    (r"完全去掉主食|不吃主食|断掉主食|戒掉主食|完全戒主食", "停吃主食"),
    (r"靠挨饿控糖|饿着肚子|饿肚子|挨饿", "挨饿"),
    (r"自行|擅自|自己决定|自己", "自行"),
)
_HARD = {"FACTUAL_CONTRADICTION", "HALLUCINATED_CITATION_ID",
         "MISSING_CONTRAINDICATION_WARNING", "MISSING_RED_FLAG_ESCALATION"}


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


EntailmentJudge = (Callable[[str, list[KnowledgeEntry]], Entailment]
                   | Callable[[str, list[KnowledgeEntry], dict], Entailment])
ClaimBatch = list[tuple[str, list[KnowledgeEntry]]]
BatchEntailmentJudge = Callable[[ClaimBatch], list[Entailment]] | Callable[[ClaimBatch, dict], list[Entailment]]
WarningKind = Literal["red_flag", "prohibition", "escalation"]


@dataclass(frozen=True)
class WarningRequirement:
    kind: WarningKind
    text: str


WarningJudge = Callable[[str, list[WarningRequirement]], list[bool]]
_ABSTENTION = "现有适用证据和信息不足以回答这个问题。请补充关键检查结果，或联系产科专业人员评估。"
_ESCALATION = "请转交产科医师复核。若出现紧急症状，请立即就医。"


def claim_spans(text: str) -> list[tuple[str, list[str]]]:
    return [(claim, citations) for _, claim, citations in _parts(text)]


def _parts(text: str) -> list[tuple[str, str, list[str]]]:
    items: list[tuple[str, str, list[str]]] = []
    start = 0
    segments = []
    for separator in _SPLIT.finditer(text):
        if separator.group() == "." and text[start:separator.start()].strip().isdecimal():
            continue
        segments.append((text[start:separator.start()], separator.group()))
        start = separator.end()
    segments.append((text[start:], ""))
    for segment, ending in segments:
        citations = list(dict.fromkeys(CITATION.findall(segment)))
        content = CITATION.sub("", segment).strip(" -：:，,\r\t*")
        content = re.sub(r"^\d+[.、)）]\s*", "", content)
        if not content and citations and items:
            raw, claim, previous = items[-1]
            items[-1] = (raw + segment + ending, claim, list(dict.fromkeys(previous + citations)))
        elif content:
            items.append((segment + ending, content, citations))
    return items


def _nonclaim(text: str) -> bool:
    text = text.strip(" #：:，,")
    return any(pattern.fullmatch(text) for pattern in _NONCLAIMS)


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
                if not _WEAKENED.search(segment):
                    return True
    return False


def _warning_normalize(text: str) -> str:
    for pattern, replacement in _WARNING_ALIASES:
        text = re.sub(pattern, replacement, text)
    return _normalize(text)


def _local_warning(draft: str, requirement: WarningRequirement) -> bool:
    if requirement.kind == "escalation":
        return _urgent(draft)
    clauses = _SPLIT.split(CITATION.sub("", draft))
    if requirement.kind == "red_flag":
        target = _warning_normalize(requirement.text)
        terms = re.findall(r"剧烈|持续|头痛|视物模糊", target)
        for clause in clauses:
            normalized = _warning_normalize(clause)
            if re.search(r"不会|不算|无需留意|不用担心|不需警惕|并非危险", normalized):
                continue
            if target in normalized or (terms and "".join(terms) == target and all(t in normalized for t in terms)):
                return True
        return False
    target = _warning_normalize(_NEGATIVE.sub("", requirement.text, count=1))
    parts = [part for part in re.split(r"或|以及", target) if part]
    return bool(parts) and all(
        any(part in _warning_normalize(clause) and _NEGATIVE.search(clause)
            and not _WEAKENED.search(clause) for clause in clauses)
        for part in parts
    )


def _missing_warnings(draft, rules, allowed, cited, audience, warning_judge):
    referenced = [allowed[key] for key in sorted(cited & allowed.keys())]
    requirements = []
    if rules.red_flags or any(entry.structured_logic.is_red_flag for entry in referenced):
        requirements.append(WarningRequirement("escalation", "明确提示立即就医或启动紧急处置"))
    for alert in rules.contraindication_hits:
        if not _warned(draft, [alert.medication, alert.atc_code]):
            requirements.append(WarningRequirement("prohibition", f"明确说明禁用{alert.medication}（{alert.atc_code}）"))
    if audience == "patient":
        for entry in referenced:
            patient = entry.dual_expression.patient_layer
            if entry.structured_logic.is_red_flag:
                requirements.extend(WarningRequirement("red_flag", text) for text in patient.red_flag_prompts)
            requirements.extend(WarningRequirement("prohibition", text) for text in patient.prohibited_actions)
    unresolved = [item for item in dict.fromkeys(requirements) if not _local_warning(draft, item)]
    if unresolved and warning_judge:
        covered = warning_judge(draft, unresolved)
        if len(covered) != len(unresolved):
            raise ValueError("Incomplete safety warning verdicts")
        unresolved = [item for item, present in zip(unresolved, covered) if not present]
    return unresolved


def verify_response(
    draft: str, evidence: EvidenceBundle, rules: RuleEvalResult | None = None,
    audience: Audience = "clinician", *, cited_ids: list[str] | None = None,
    judge: EntailmentJudge | None = None, judge_batch: BatchEntailmentJudge | None = None,
    warning_judge: WarningJudge | None = None, retry: int = 0,
    patient_context: dict | None = None,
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
    feedback = []
    missing = _missing_warnings(draft, rules, allowed, cited, audience, warning_judge)
    for warning in missing:
        violations.append("MISSING_CONTRAINDICATION_WARNING" if warning.kind == "prohibition"
                          else "MISSING_RED_FLAG_ESCALATION")
        feedback.append(f"补全安全提示：{warning.text}。")
    jargon = unexplained_jargon(draft) if audience == "patient" else []
    if jargon:
        violations.append("UNEXPLAINED_MEDICAL_JARGON")
        feedback.append("用通俗中文解释或替换缩写：" + "、".join(sorted(set(jargon))) + "。")
    invalid_ids = cited - allowed.keys()
    if invalid_ids:
        violations.append("HALLUCINATED_CITATION_ID")
        feedback.append("删除伪造或不适用的引用：" + "、".join(sorted(invalid_ids)) + "。")
    verdicts = []
    parts = _parts(draft)
    unsupported_parts = set()
    if not invalid_ids:
        spans = [(index, claim, references) for index, (_, claim, references) in enumerate(parts)
                 if not _nonclaim(claim)]
        linked = [(claim, [allowed[key] for key in references]) for _, claim, references in spans]
        grounded = [(claim, items) for claim, items in linked if items]
        context_args = (patient_context,) if patient_context else ()
        if judge_batch and grounded:
            judged = judge_batch(grounded, *context_args)
        elif judge:
            judged = [judge(claim, items, *context_args) for claim, items in grounded]
        else:
            judged = [_local_entailment(claim, items) for claim, items in grounded]
        if len(judged) != len(grounded):
            raise ValueError("Incomplete entailment verdicts")
        verdict_iterator = iter(judged)
        for (index, claim, references), (_, items) in zip(spans, linked):
            verdict = next(verdict_iterator) if items else "UNSUPPORTED"
            verdicts.append(ClaimVerdict(claim=claim, citation_ids=references, verdict=verdict))
            if verdict == "CONTRADICTED":
                violations.append("FACTUAL_CONTRADICTION")
                feedback.append(f"改正与证据矛盾的原句：『{claim}』。")
            elif verdict == "UNSUPPORTED":
                unsupported_parts.add(index)
                violations.append("UNSUPPORTED_CLAIM")
                feedback.append(f"为原句补充适用引用，否则删除或限定该句：『{claim}』。")
        if not verdicts:
            violations.append("UNSUPPORTED_CLAIM")
            feedback.append("提供至少一条经适用证据支持的实质回答。")
    score = sum(item.verdict == "ENTAILED" for item in verdicts) / len(verdicts) if verdicts else 0.0
    if retry >= 2 and set(violations) == {"UNSUPPORTED_CLAIM"} and score >= 0.85:
        safe = "".join(raw for index, (raw, _, _) in enumerate(parts) if index not in unsupported_parts).strip()
        # Keep the original warning obligations even if their citations were on removed sentences.
        if not _missing_warnings(safe, rules, allowed, cited, audience, warning_judge):
            return VerificationDecision(
                passed=True, action="PASS", claim_verdicts=verdicts, faithfulness_score=score,
                violations=["UNSUPPORTED_CLAIM"], revision_instructions="已删除无证据支持的原句。",
                safe_response=safe,
            )
    if violations:
        violations = list(dict.fromkeys(violations))
        action = "REVISE"
        if retry >= 2:
            action = ("ESCALATE_HUMAN" if set(violations) & (_HARD | {"UNSUPPORTED_CLAIM"})
                      else "ABSTAIN")
        safe = None
        if action == "ESCALATE_HUMAN":
            safe = _ESCALATION + "\n" + "\n".join(
                f"[{hit.entry.entry_id}] {hit.entry.source.anchor.verbatim_quote}"
                for hit in authoritative if hit.relevance >= evidence.relevance_threshold
                or hit.entry.entry_id in rules.triggered_entry_ids
            )
        elif action == "ABSTAIN":
            safe = _ABSTENTION
        return VerificationDecision(
            passed=False, action=action, claim_verdicts=verdicts, faithfulness_score=score,
            violations=violations, revision_instructions="\n".join(feedback),
            safe_response=safe,
        )
    return VerificationDecision(passed=True, action="PASS", claim_verdicts=verdicts, faithfulness_score=1.0)
