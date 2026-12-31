"""V1–V4 deterministic OpenCKP validation."""

from collections import Counter
from datetime import date
from hashlib import sha256
from importlib.resources import files
from itertools import combinations
from pathlib import Path
import os

from dotenv import load_dotenv
import networkx as nx
from pydantic import ValidationError
from pyshacl import validate as shacl_validate
from rdflib import Graph, Namespace, RDF
import yaml

from .graph_store import CKK, rdf_graph
from .governance import approved_reviewers, requires_dual_review
from .models import ClinicalPathway, KnowledgeEntry, PackManifest, ValidationIssue, ValidationReport
from .pack_loader import canonical, content_hash, eligible_status, pathway_files, raw_entries, read_data, read_optional
from .rule_engine import ClinicalRule, validate_logic
from .terminology import CLINICAL_METRIC_SPECS, normalize_unit

SH = Namespace("http://www.w3.org/ns/shacl#")
AUTHORITY = {"L1", "L2"}


def evaluation_date() -> date:
    load_dotenv(encoding="utf-8")
    return date.fromisoformat(os.environ.get("CKK_EVAL_DATE", "2026-12-30"))


def issue(code: str, message: str, *entries: KnowledgeEntry, path: str | None = None):
    return ValidationIssue(
        code=code, message=message, entry_ids=[entry.entry_id for entry in entries], path=path
    )


def _check_invariants(entry: KnowledgeEntry, report: ValidationReport) -> None:
    logic, expression = entry.structured_logic, entry.dual_expression.patient_layer
    if entry.status == "published" and requires_dual_review(entry) and len(approved_reviewers(entry)) < 2:
        report.errors.append(issue("ERR_DUAL_REVIEW_REQUIRED", "高风险发布条目须有两名人工审核者批准。", entry))
    if (
        logic.is_red_flag and not any(text.strip() for text in expression.red_flag_prompts)
        or logic.contraindications
        and not (any(text.strip() for text in expression.prohibited_actions)
                 or expression.safety_disclaimer.strip())
    ):
        report.errors.append(issue("ERR_PATIENT_REDFLAG_MISSING", "患者层缺少必需安全提示。", entry))
    anchor = entry.source.anchor
    if entry.knowledge_level in AUTHORITY and (
        not anchor.verbatim_quote.strip()
        or sha256(anchor.verbatim_quote.encode("utf-8")).hexdigest() != anchor.quote_sha256
        or (anchor.span_start is None) != (anchor.span_end is None)
        or (anchor.span_start is not None and anchor.span_end is not None
            and anchor.span_end <= anchor.span_start)
    ):
        report.errors.append(issue("ERR_SOURCE_ANCHOR", "来源引文、坐标或摘要校验失败。", entry))
    if entry.source.review_due_date < entry.source.effective_date:
        report.errors.append(issue("ERR_SOURCE_DATES", "复审日期早于生效日期。", entry))


def _check_metrics(entry: KnowledgeEntry, report: ValidationReport) -> None:
    scope = entry.applicability
    if (scope.gestational_weeks_min is not None and scope.gestational_weeks_max is not None
            and scope.gestational_weeks_min > scope.gestational_weeks_max):
        report.errors.append(issue("ERR_METRIC_UNIT_OR_BOUND", "孕周下界大于上界。", entry))
    for index, clause in enumerate(entry.structured_logic.conditions):
        spec = CLINICAL_METRIC_SPECS.get(clause.metric)
        if spec is None or clause.operator == "present":
            continue
        try:
            normalized = normalize_unit(clause.value, clause.unit or "", spec.unit)
            if not spec.lower <= normalized <= spec.upper:
                raise ValueError("数值超出生理校验域")
            if clause.standard_code is not None and clause.standard_code != spec.code:
                raise ValueError("指标与 LOINC 编码不匹配")
        except ValueError as error:
            report.errors.append(issue("ERR_METRIC_UNIT_OR_BOUND", f"{clause.metric}: {error}", entry,
                                       path=f"structured_logic.conditions.{index}"))
        else:
            if normalized != clause.value or (clause.unit or "").casefold() != spec.unit.casefold():
                report.warnings.append(issue("WARN_UNIT_CONVERTED", f"{clause.metric}: {normalized} {spec.unit}", entry))


def _check_shacl(entries: list[KnowledgeEntry], report: ValidationReport) -> None:
    if not entries:
        return
    graph = rdf_graph(entries)
    shapes = Graph().parse(data=files("ckk").joinpath("core-medical.shacl.ttl").read_text(
        encoding="utf-8"), format="turtle")
    conforms, results, _ = shacl_validate(graph, shacl_graph=shapes)
    if not conforms:
        for node in sorted(results.subjects(RDF.type, SH.ValidationResult), key=lambda node: (
            str(results.value(node, SH.focusNode)), str(results.value(node, SH.sourceShape)),
            str(results.value(node, SH.resultMessage)),
        )):
            focus = results.value(node, SH.focusNode)
            entry_id = graph.value(focus, CKK.entryId)
            report.errors.append(ValidationIssue(
                code="ERR_SHACL", message=str(results.value(node, SH.resultMessage)),
                entry_ids=[str(entry_id)] if entry_id else [], path=str(focus),
            ))


def _overlap(left: KnowledgeEntry, right: KnowledgeEntry) -> bool:
    a, b = left.applicability, right.applicability
    return max(
        0 if a.gestational_weeks_min is None else a.gestational_weeks_min,
        0 if b.gestational_weeks_min is None else b.gestational_weeks_min,
    ) <= min(
        45 if a.gestational_weeks_max is None else a.gestational_weeks_max,
        45 if b.gestational_weeks_max is None else b.gestational_weeks_max,
    )


def _thresholds(entry: KnowledgeEntry) -> dict:
    metrics = {}
    for clause in entry.structured_logic.conditions:
        spec = CLINICAL_METRIC_SPECS.get(clause.metric)
        value, unit = clause.value, clause.unit
        if spec is not None and unit:
            try:
                value, unit = normalize_unit(value, unit, spec.unit), spec.unit
            except ValueError:
                pass  # V2 reports the unit error separately.
        metrics.setdefault(clause.metric, set()).add(canonical([clause.operator, value, unit]))
    return metrics


def _medications(entry: KnowledgeEntry) -> set:
    return {(action.standard_code or action.action_text, action.dosage_spec)
            for action in entry.structured_logic.recommended_actions if action.action_type == "medicate"}


def _check_conflicts(entries, conflicts, report, strict, research, eval_date):
    active = [entry for entry in entries if eligible_status(entry, research=research)
              and entry.knowledge_level in AUTHORITY]
    for entry in entries:
        if eval_date > entry.source.review_due_date:
            report.warnings.append(issue("WARN_STALE_ENTRY", "条目超过复审日期。", entry))
    for left, right in combinations(active, 2):
        if (left.clinical_topic != right.clinical_topic
                or left.source.source_id == right.source.source_id or not _overlap(left, right)):
            continue
        a, b = _thresholds(left), _thresholds(right)
        differs = any(a[key] != b[key] for key in a.keys() & b.keys())
        registered = (left.conflict_group_id is not None
                      and left.conflict_group_id == right.conflict_group_id
                      and left.conflict_group_id in conflicts)
        if (differs or _medications(left) != _medications(right)) and not registered:
            target = report.errors if strict else report.warnings
            target.append(issue("WARN_UNREGISTERED_CONFLICT", "同主题指南差异未登记。", left, right))


def validate_entries(records: list, *, conflicts: dict | None = None,
                     strict: bool = False, research: bool = False,
                     eval_date: date | None = None) -> ValidationReport:
    report = ValidationReport()
    entries: list[KnowledgeEntry] = []
    for record in records:
        try:
            entry = record if isinstance(record, KnowledgeEntry) else KnowledgeEntry.model_validate_json(canonical(record))
        except (TypeError, ValueError) as error:
            report.errors.append(issue("ERR_SCHEMA", str(error)))
            continue
        entries.append(entry)
        _check_invariants(entry, report)
    ids = Counter(entry.entry_id for entry in entries)
    for entry_id, count in ids.items():
        if count > 1:
            report.errors.append(ValidationIssue(code="ERR_DUPLICATE_ENTRY", message="条目标识重复。",
                                                 entry_ids=[entry_id]))
    for entry in entries:
        _check_metrics(entry, report)
    _check_shacl(entries, report)
    _check_conflicts(entries, conflicts or {}, report, strict, research, eval_date or evaluation_date())
    return report


def _validate_pathways(directory, pack_id, entries, rules, report):
    seen = set()
    for path in pathway_files(directory):
        relative = path.relative_to(directory).as_posix()

        def error(code, message):
            report.errors.append(issue(code, message, path=relative))

        try:
            pathway = ClinicalPathway.model_validate_json(canonical(read_data(path)))
        except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
            error("ERR_PATHWAY_SCHEMA", str(exc))
            continue
        if pathway.pathway_id in seen or pathway.pack_id != pack_id:
            error("ERR_PATHWAY_ID", f"路径标识重复或所属包不符：{pathway.pathway_id}")
        seen.add(pathway.pathway_id)
        published = pathway.status == "published"
        if published and len(approved_reviewers(pathway)) < 2:
            error("ERR_PATHWAY_DUAL_REVIEW_REQUIRED", f"发布路径须有两名独立人工审核者批准：{pathway.pathway_id}")
        nodes = {node.node_id: node for node in pathway.nodes}
        if len(nodes) != len(pathway.nodes) or pathway.start_node_id not in nodes:
            error("ERR_PATHWAY_NODE", "节点标识须唯一，且起始节点须存在。")
        scope = pathway.applicability
        if (scope.gestational_weeks_min is not None and scope.gestational_weeks_max is not None
                and scope.gestational_weeks_min > scope.gestational_weeks_max):
            error("ERR_PATHWAY_SCOPE", "路径适用孕周下界大于上界。")
        graph = nx.DiGraph()
        graph.add_nodes_from(nodes)
        for edge in pathway.transitions:
            if edge.from_node_id not in nodes or edge.to_node_id not in nodes:
                error("ERR_PATHWAY_TRANSITION", f"悬空转移：{edge.from_node_id} → {edge.to_node_id}")
                continue
            if nodes[edge.from_node_id].node_type == "terminal":
                error("ERR_PATHWAY_TRANSITION", f"终端节点存在出边：{edge.from_node_id}")
            try:
                validate_logic(edge.condition_logic)
            except ValueError as exc:
                error("ERR_PATHWAY_TRANSITION", str(exc))
            graph.add_edge(edge.from_node_id, edge.to_node_id)
        if pathway.start_node_id in nodes:
            reachable = nx.descendants(graph, pathway.start_node_id) | {pathway.start_node_id}
            ends = [node_id for node_id, node in nodes.items() if node.node_type in {"terminal", "escalate"}]
            exits = set(ends).union(*(nx.ancestors(graph, end) for end in ends))
            for node_id in sorted(set(nodes) - set(ends)):
                if node_id not in reachable:
                    error("ERR_PATHWAY_UNREACHABLE", f"节点不可达：{node_id}")
                elif node_id not in exits:
                    error("ERR_PATHWAY_NO_EXIT", f"节点无法到达终端或升级节点：{node_id}")
        for node in nodes.values():
            ids = list(node.entry_ids)
            if node.rule_id:
                if node.rule_id not in rules:
                    error("ERR_PATHWAY_REFERENCE", f"节点 {node.node_id} 引用了无效规则：{node.rule_id}")
                else:
                    ids.append(rules[node.rule_id].entry_id)
            for entry_id in dict.fromkeys(ids):
                entry = entries.get(entry_id)
                if (entry is None or entry.knowledge_level not in AUTHORITY
                        or entry.status in {"rejected", "deprecated"}
                        or (published and (entry.status != "published" or not approved_reviewers(entry)))):
                    error("ERR_PATHWAY_REFERENCE", f"节点 {node.node_id} 引用了不存在或状态无效的权威条目：{entry_id}")


def validate_pack(directory: Path, *, strict: bool = False, research: bool = False,
                  verify_hash: bool = True) -> ValidationReport:
    try:
        manifest = PackManifest.model_validate_json(canonical(read_data(directory / "manifest.yaml")))
        records = raw_entries(directory)
        rules = read_optional(directory / "rules/triggers_redflags.json", [])
        conflicts = read_optional(directory / "entries/conflicts_resolution.yaml", {})
        if not isinstance(rules, list) or not isinstance(conflicts, dict):
            raise ValueError("规则文件须为数组，冲突登记表须为映射。")
        matches = not verify_hash or content_hash(directory) == manifest.content_sha256
    except (OSError, TypeError, ValueError, yaml.YAMLError) as error:
        return ValidationReport(errors=[issue("ERR_PACK_FORMAT", str(error))])
    report = validate_entries(records, conflicts=conflicts, strict=strict, research=research)
    if not matches:
        report.errors.append(issue("ERR_CONTENT_HASH", "知识包内容与清单摘要不符。"))
    entries = {}
    for record in records:
        try:
            entry = KnowledgeEntry.model_validate_json(canonical(record))
        except (ValidationError, TypeError, ValueError):
            continue
        if entry.pack_id != manifest.pack_id:
            report.errors.append(issue("ERR_PACK_ID", "条目包标识与清单不符。", entry))
        entries[entry.entry_id] = entry
    observed = dict(Counter(entry.knowledge_level for entry in entries.values()))
    if observed != {level: count for level, count in manifest.entry_counts_by_level.items() if count}:
        report.errors.append(issue("ERR_ENTRY_COUNTS", "清单中的分层计数与内容不符。"))
    rule_links = set()
    rule_ids = set()
    valid_rules = {}
    for record in rules:
        try:
            rule = ClinicalRule.model_validate_json(canonical(record))
            validate_logic(rule.logic)
            if rule.rule_id in rule_ids:
                raise ValueError(f"重复规则 ID: {rule.rule_id}")
            rule_ids.add(rule.rule_id)
            entry = entries.get(rule.entry_id)
            if entry is None or entry.structured_logic.deterministic_rule_id != rule.rule_id:
                raise ValueError(f"规则未与条目双向绑定: {rule.rule_id}")
            if entry.structured_logic.is_red_flag and not rule.escalation.strip():
                raise ValueError(f"红旗规则未声明升级处置: {rule.rule_id}")
            valid_rules[rule.rule_id] = rule
            rule_links.add((rule.entry_id, rule.rule_id))
        except (ValueError, TypeError) as error:
            report.errors.append(issue("ERR_RULE", str(error)))
    for entry in entries.values():
        rule_id = entry.structured_logic.deterministic_rule_id
        if rule_id and (entry.entry_id, rule_id) not in rule_links:
            report.errors.append(issue("ERR_RULE", f"缺少规则定义: {rule_id}", entry))
    _validate_pathways(directory, manifest.pack_id, entries, valid_rules, report)
    return report
