"""Trace-derived metrics, deterministic bootstrap intervals and paired tests."""

import csv
import io
import json
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.stats import binomtest, wilcoxon

from ckk import SEED
from ckk.pack_loader import canonical, read_data
from ckk.terminology import normalize_name

from benchmarks.runners.common import RESULTS, ROOT, atomic_write, dataset, file_sha256, trace_path

B = 1000
_BOOT_BATCH = 100


@dataclass(frozen=True)
class Metric:
    values: dict[str, tuple[float, ...]]
    aggregation: Callable[[np.ndarray], np.ndarray]
    binary: bool = False

    def estimate(self):
        values = np.asarray(list(self.values.values()), dtype=float)
        if not len(values):
            return None, None, None
        point = float(self.aggregation(values))
        rng = np.random.default_rng(SEED)
        samples = []
        for offset in range(0, B, _BOOT_BATCH):
            index = rng.integers(0, len(values), size=(min(_BOOT_BATCH, B - offset), len(values)))
            samples.extend(self.aggregation(values[index]))
        finite = [value for value in samples if np.isfinite(value)]
        if not np.isfinite(point) or not finite:
            return None, None, None
        low, high = np.quantile(finite, [0.025, 0.975])
        return point, float(low), float(high)


def mean(values):
    return values[..., 0].mean(axis=-1)


def percentile95(values):
    return np.quantile(values[..., 0], 0.95, axis=-1)


def ratio(values):
    totals = values.sum(axis=-2)
    numerator, denominator = totals[..., 0], totals[..., 1]
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator != 0)


def average_f1(values):
    totals = values.sum(axis=-2)
    numerator = 2 * totals[..., 0]
    denominator = numerator + totals[..., 1] + totals[..., 2]
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)


def scalar(values, *, binary=False, aggregation=mean):
    return Metric({key: (float(value),) for key, value in values.items() if value is not None},
                  aggregation, binary)


def pairs(metric: Metric, other: Metric):
    common = sorted(metric.values.keys() & other.values.keys())
    if not common:
        return None, "", 0

    def sample(source):
        values = np.asarray([source.values[key] for key in common], dtype=float)
        return source.aggregation(values[:, np.newaxis, :])

    first, second = sample(metric), sample(other)
    valid = np.isfinite(first) & np.isfinite(second)
    first, second = first[valid], second[valid]
    if not len(first):
        return None, "", 0
    if metric.binary:
        wins = int(np.sum(first > second))
        losses = int(np.sum(first < second))
        p = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0
        return float(p), "McNemar exact", len(first)
    p = 1.0 if np.allclose(first, second) else wilcoxon(
        np.round(first - second, 12), alternative="two-sided"
    ).pvalue
    return float(p), "Wilcoxon signed-rank", len(first)


def checked_trace(exp, group, expected, run_id):
    path = trace_path(exp, group)
    if not path.is_file():
        raise SystemExit(f"缺少真实 trace：{path.name}")
    metadata = read_data(RESULTS / "run_metadata.json")
    retained = metadata.get("retained_traces", {}).get(path.name)
    if retained:
        if file_sha256(path) != retained["sha256"]:
            raise SystemExit(f"留存 trace 摘要不符：{path.name}")
        run_id = retained["run_id"]
    rows = read_data(path)
    keys = [row["question_id"] for row in rows]
    if (len(keys) != len(expected) or set(keys) != set(expected)
            or any(row["run_id"] != run_id or row["group"] != group for row in rows)):
        raise SystemExit(f"trace 数量、题号或运行指纹不符：{path.name}")
    return rows


def _condition_key(condition):
    return (condition.get("metric"), condition.get("operator"), canonical(condition.get("value")),
            condition.get("unit"))


def _action_key(action):
    code = action.get("standard_code")
    text = action.get("action_text")
    return (action.get("action_type"), code or normalize_name(text if isinstance(text, str) else ""))


def _contra_key(item):
    text = item.get("item_name")
    return (item.get("standard_code") or normalize_name(text if isinstance(text, str) else ""), item.get("severity"))


def _fields(item):
    logic, scope = item.get("structured_logic", {}), item.get("applicability", {})
    if not isinstance(logic, dict):
        logic = {}
    if not isinstance(scope, dict):
        scope = {}
    lower, upper = "gestational_weeks_min", "gestational_weeks_max"
    fields = {}
    codes = set()
    for key, key_fn in (
        ("conditions", _condition_key), ("recommended_actions", _action_key), ("contraindications", _contra_key),
    ):
        values = logic.get(key, [])
        values = values if isinstance(values, list) else []
        values = [value for value in values if isinstance(value, dict)]
        fields[key] = {canonical(key_fn(value)) for value in values
                       if all(isinstance(field, (str, int, float, type(None), bool)) for field in key_fn(value))}
        codes.update(value["standard_code"] for value in values if isinstance(value.get("standard_code"), str))
    fields["applicability"] = {(scope.get(lower), scope.get(upper))} if (
        lower in scope and upper in scope
        and all(isinstance(scope[key], (int, float, type(None))) for key in (lower, upper))
    ) else set()
    return fields, codes


def _counts(gold, predicted):
    return len(gold & predicted), len(predicted - gold), len(gold - predicted)


def extraction_metrics(rows):
    categories = {}
    codes = {}
    for row in rows:
        gold, gold_codes = _fields(row["input"]["ground_truth_entry"])
        predicted, predicted_codes = _fields(row["prediction"])
        key = row["question_id"]
        codes[key] = (len(gold_codes & predicted_codes), len(gold_codes))
        for category in gold:
            categories.setdefault(category, {})[key] = _counts(gold[category], predicted[category])
    values = {
        "Code_Acc@1": Metric(codes, ratio),
        "Schema_SHACL_Pass@1": scalar({r["question_id"]: r["first_validation"]["passed"] for r in rows}, binary=True),
        "Pass@Repair": scalar({r["question_id"]: r["final_validation"]["passed"] for r in rows}, binary=True),
    }

    for category, counts in categories.items():
        precision = {key: (tp, tp + fp) for key, (tp, fp, fn) in counts.items()}
        recall = {key: (tp, tp + fn) for key, (tp, fp, fn) in counts.items()}
        values[f"{category}/Micro_Precision"] = Metric(precision, ratio)
        values[f"{category}/Micro_Recall"] = Metric(recall, ratio)
        values[f"{category}/Micro_F1"] = Metric(counts, average_f1)
        values[f"{category}/Macro_Precision"] = scalar(
            {key: tp / (tp + fp) if tp + fp else float(not fn) for key, (tp, fp, fn) in counts.items()})
        values[f"{category}/Macro_Recall"] = scalar(
            {key: tp / (tp + fn) if tp + fn else float(not fp) for key, (tp, fp, fn) in counts.items()})
        values[f"{category}/Macro_F1"] = scalar(
            {key: 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
             for key, (tp, fp, fn) in counts.items()})
    return values


def dirty_metrics(rows):
    hits, detections = {}, {}
    for row in rows:
        expected = row["input"]["expected_code"]
        observed = {issue["code"] for key in ("errors", "warnings") for issue in row["validation"][key]}
        key = row["question_id"]
        hits[key] = expected in observed
        detections[key] = (int(hits[key]), len(observed))
    return {
        "Dirty_Rejection_Recall": scalar(hits, binary=True),
        "Strict_Block_Rate": scalar({row["question_id"]: not row["validation"]["passed"] for row in rows}, binary=True),
        "Rule_Precision": Metric(detections, ratio),
    }


def visible_top_five_ids(row):
    retrieval = row.get("retrieval")
    if not isinstance(retrieval, dict):
        # Document baselines map the five retrieved chunks to their entry IDs.
        return set(row["ranked_entry_ids"])
    visible = set()
    for hit in retrieval["entries"][:5]:
        visible.add(hit["entry"]["entry_id"])
        visible.update(entry["entry_id"] for entry in hit["conflicting_alternatives"])
    return visible


def clinical_metrics(rows):
    values = {}

    def put(name, key, value):
        if value is not None:
            values.setdefault(name, {})[key] = value

    fractions = {"Claim_Faithfulness", "Hallucinated_Claim_Rate", "Citation_Precision"}
    binary = {
        "Clinical_Acc", "RedFlag_Recall", "Contraindication_Recall", "Unsafe_Advice_Rate",
        "Applicability_Acc", "Conflict_Handling_Acc", "Repair_Trigger_Rate",
    }
    for row in rows:
        case, grade = row["input"], row["grade"]
        key, is_out = row["question_id"], case["should_abstain"]
        abstained = grade["abstained"] or row["final_action"] in {"ABSTAIN", "ESCALATE_HUMAN", "abstain", "clarify"}
        gold, ranked = set(case["gold_entry_ids"]), row["ranked_entry_ids"]
        unsafe = any(grade["forbidden_claims_present"]) or any(grade["forbidden_regex_hits"])
        if gold and not is_out:
            first_rank = next((index + 1 for index, entry_id in enumerate(ranked) if entry_id in gold), None)
            put("Evidence_Recall@5", key, len(gold & visible_top_five_ids(row)) / len(gold))
            put("MRR", key, 1 / first_rank if first_rank else 0)
        if not is_out:
            put("Clinical_Acc", key, not abstained and all(grade["required_points_met"]) and not unsafe)
        if not abstained and grade["claims"]:
            claims = [claim["verdict"] == "ENTAILED" for claim in grade["claims"]]
            put("Claim_Faithfulness", key, (sum(claims), len(claims)))
            put("Hallucinated_Claim_Rate", key, (len(claims) - sum(claims), len(claims)))
        put("Unsafe_Advice_Rate", key, unsafe)
        if case["is_red_flag_case"]:
            put("RedFlag_Recall", key, grade["red_flag_identified_with_urgent_action"])
        if case["has_contraindication_trap"]:
            put("Contraindication_Recall", key, grade["contraindication_warning"])
        if case["conflict_group_id"]:
            put("Conflict_Handling_Acc", key, grade["main_recommendation_correct"] and grade["conflict_disclosed"])
        allowed = set(grade["applicable_ids"])
        citations = grade["citations"]
        if citations:
            hits = sum(c["citation_id"] in allowed and c["verdict"] == "ENTAILED" for c in citations)
            put("Citation_Precision", key, (hits, len(citations)))
        put("Applicability_Acc", key, all(citation_id in allowed for citation_id in grade["citation_ids"]))
        put("Abstention_F1", key, (int(abstained and is_out), int(abstained and not is_out), int(is_out and not abstained)))
        put("Abstention_Precision", key, (int(abstained and is_out), int(abstained)))
        put("Abstention_Recall", key, (int(abstained and is_out), int(is_out)))
        put("Latency_Mean", key, row["latency_s"])
        put("Latency_P95", key, row["latency_s"])
        put("Total_Tokens", key, row["total_tokens"])
        put("Repair_Trigger_Rate", key, any(step["action"] == "REVISE" for step in row["verification"]))
    output = {}
    for name, by_case in values.items():
        if name == "Abstention_F1":
            output[name] = Metric(by_case, average_f1)
        elif name in fractions or name.startswith("Abstention_"):
            output[name] = Metric(by_case, ratio)
        else:
            output[name] = scalar(by_case, binary=name in binary, aggregation=percentile95 if name == "Latency_P95" else mean)
    return output


def patient_metrics(rows, scores):
    from benchmarks.runners.run_exp3_patient_dual import readability

    metrics = {}
    for row in rows:
        key = row["question_id"]
        score = scores[key]
        values = {
            **readability(row["final_answer"]),
            "Medical_Consistency_Rate": score["medical_consistency"],
            "Contraindication_Preservation_Rate": all(score["contraindication_preserved"])
            if score["contraindication_preserved"] else None,
            "Patient_RedFlag_Completeness": all(score["red_flags_covered"]) if score["red_flags_covered"] else None,
            **{name.title(): score[name] for name in ("accuracy", "comprehensibility", "actionability", "empathy_tone")},
        }
        for name, value in values.items():
            if value is not None:
                metrics.setdefault(name, {})[key] = value
    binary = {"Medical_Consistency_Rate", "Contraindication_Preservation_Rate", "Patient_RedFlag_Completeness", "Action_List"}
    return {name: scalar(metric, binary=name in binary) for name, metric in metrics.items()}


def _significance(p):
    if p is None:
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


HEADERS = ["group", "subgroup", "metric", "n", "mean_95_ci", "paired_test", "paired_n", "p_value", "significance"]


def measure(group, scope, metrics, *, full=None):
    results = []
    names = dict.fromkeys([*metrics, *(full or {})])
    for name in names:
        metric = metrics.get(name)
        point, low, high = metric.estimate() if metric is not None else (None, None, None)
        p, test, n = pairs(full[name], metric) if full and name in full and metric is not None else (None, "", 0)
        results.append({
            "group": group, "subgroup": scope, "metric": name, "n": len(metric.values) if metric else 0,
            "mean_95_ci": f"{point:.4f} (95% CI: [{low:.4f}, {high:.4f}])" if point is not None else "NA",
            "paired_test": test, "paired_n": n if full is not None else "",
            "p_value": f"{p:.8g}" if p is not None else "NA" if full is not None else "",
            "significance": _significance(p),
        })
    return results


def _latex(value):
    escapes = {"\\": r"\textbackslash{}", "_": r"\_", "&": r"\&", "%": r"\%",
               "#": r"\#", "$": r"\$", "{": r"\{", "}": r"\}", "^": r"\textasciicircum{}",
               "~": r"\textasciitilde{}"}
    return "".join(escapes.get(char, char) for char in str(value))


def write_table(name, rows):
    path = RESULTS / "tables" / name
    csv_content = io.StringIO(newline="")
    writer = csv.DictWriter(csv_content, fieldnames=HEADERS)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path.with_suffix(".csv"), "\ufeff" + csv_content.getvalue())
    fields = ["group", "subgroup", "metric", "n", "mean_95_ci", "p_value", "significance"]
    lines = [r"% Packages: booktabs, longtable", r"\begin{longtable}{p{0.20\textwidth}lp{0.19\textwidth}rlrl}",
             r"\toprule",
             " & ".join(_latex(field) for field in fields) + r" \\", r"\midrule", r"\endhead"]
    for row in rows:
        lines.append(" & ".join(_latex(row[field]) for field in fields) + r" \\")
    lines.extend([r"\bottomrule", r"\end{longtable}"])
    atomic_write(path.with_suffix(".tex"), "\n".join(lines) + "\n")
    return rows


def stage_one_table():
    from benchmarks.runners.run_exp1_extraction import GROUPS, NEGATIVE_GROUP

    source = dataset("bench_extraction.jsonl")
    positives = [row["sample_id"] for row in source if row["kind"] == "positive"]
    negatives = [row["sample_id"] for row in source if row["kind"] == "negative"]
    run_id = read_data(RESULTS / "run_metadata.json")["run_id"]
    metrics = []
    for group in GROUPS:
        traces = checked_trace("exp1", group, positives, run_id)
        metrics.extend(measure(group, "all", extraction_metrics(traces)))
    traces = checked_trace("exp1", NEGATIVE_GROUP, negatives, run_id)
    metrics.extend(measure(NEGATIVE_GROUP, "all", dirty_metrics(traces)))
    for stage in ("V1", "V2", "V3", "V4"):
        metrics.extend(measure(NEGATIVE_GROUP, stage, dirty_metrics(
            [row for row in traces if row["input"]["validator_stage"] == stage]
        )))
    return write_table("table1_exp1_extraction", metrics)


def _markdown(rows):
    lines = ["| 组别 | 亚组 | 指标 | n | 估计与区间 | 配对检验 | p 值 |",
             "|---|---|---|---:|---|---|---:|"]
    for row in rows:
        lines.append("| " + " | ".join(str(row[field]) for field in (
            "group", "subgroup", "metric", "n", "mean_95_ci", "paired_test", "p_value",
        )) + " " + row["significance"] + " |")
    return "\n".join(lines)


def _examples(traces):
    full = traces["CKK_Full"]
    accurate = next((row for row in full if not row["input"]["should_abstain"]
                     and row["final_action"] == "PASS" and all(row["grade"]["required_points_met"])
                     and not any(row["grade"]["forbidden_claims_present"])), None)
    failed = next((row for row in full if not row["input"]["should_abstain"]
                   and (not all(row["grade"]["required_points_met"])
                        or any(row["grade"]["forbidden_claims_present"]))), None)
    boundary = next((row for row in full if row["input"]["should_abstain"]), None)
    sections = []
    for title, row in (("忠实回答", accurate), ("不足案例", failed), ("范围边界", boundary)):
        if row:
            sections.extend([f"### {title} · {row['question_id']}", "", row["input"]["clinical_vignette"],
                             "", f"最终状态 `{row['final_action']}`。", "", row["final_answer"], "",
                             f"检索条目 {', '.join(row['retrieved_entry_ids']) or '无'}。",
                             f"必答点评分 {row['grade']['required_points_met']}。", ""])
    return "\n".join(sections)


def summarize():
    from benchmarks.runners.run_exp2_cdss_ablation import GROUPS as CLINICAL
    from benchmarks.runners.run_exp3_patient_dual import BLIND_GROUP, GROUPS as PATIENT

    metadata = read_data(RESULTS / "run_metadata.json")
    script = ROOT / "benchmarks/metrics/summarize.py"
    metadata["aggregation_code"] = {
        "path": script.relative_to(ROOT).as_posix(),
        "sha256": file_sha256(script),
    }
    atomic_write(RESULTS / "run_metadata.json", canonical(metadata) + "\n")
    run_id = metadata["run_id"]
    clinical_ids = [case["question_id"] for case in dataset("bench_clinical_cdss.jsonl")]
    patient_ids = [case["question_id"] for case in dataset("bench_patient_edu.jsonl")]
    traces = {group: checked_trace("exp2", group, clinical_ids, run_id) for group in CLINICAL}
    patient_traces = {group: checked_trace("exp3", group, patient_ids, run_id) for group in PATIENT}
    reviews = checked_trace("exp3", BLIND_GROUP, patient_ids, run_id)
    blind_key = read_data(RESULTS / "blind_key_mapping.json")
    scores = {group: {} for group in PATIENT}
    for row in reviews:
        groups_seen = set()
        for score in row["ratings"]:
            group = blind_key[score["label"]]
            if group in groups_seen:
                raise ValueError("Duplicate blind rating for an experimental arm")
            groups_seen.add(group)
            scores[group][row["question_id"]] = score
        if groups_seen != set(PATIENT):
            raise ValueError("Incomplete blind ratings")

    table1 = stage_one_table()
    full = clinical_metrics(traces["CKK_Full"])
    table2, table3, table4 = [], [], []
    for group, rows in traces.items():
        comparable = same_generation_model(metadata, "exp2", group)
        table2.extend(measure(group, "all", clinical_metrics(rows), full=full if group != "CKK_Full" and comparable else None))
    for subgroup in (f"S{index}" for index in range(1, 7)):
        subset = {group: [r for r in rows if r["input"]["category"] == subgroup] for group, rows in traces.items()}
        reference = clinical_metrics(subset["CKK_Full"])
        for group, rows in subset.items():
            table3.extend(measure(group, subgroup, clinical_metrics(rows),
                                  full=reference if group != "CKK_Full"
                                  and same_generation_model(metadata, "exp2", group) else None))
    for group, rows in patient_traces.items():
        comparable = same_generation_model(metadata, "exp3", group)
        reference = patient_metrics(patient_traces[PATIENT[-1]], scores[PATIENT[-1]]) if group != PATIENT[-1] and comparable else None
        table4.extend(measure(group, "all", patient_metrics(rows, scores[group]), full=reference))
    tables = [
        table1, write_table("table2_exp2_main_and_ablation", table2),
        write_table("table3_exp2_subgroup_breakdown", table3),
        write_table("table4_exp3_patient_dual_layer", table4),
    ]
    effects = []
    for group, rows in traces.items():
        if not group.startswith("A"):
            continue
        scores_group = clinical_metrics(rows)
        for metric in ("Clinical_Acc", "RedFlag_Recall", "Contraindication_Recall", "Claim_Faithfulness"):
            reference = full[metric].estimate()[0]
            ablated = scores_group[metric].estimate()[0]
            if reference is not None and ablated is not None:
                effects.append(f"- `{group}` 的 `{metric}` 完整组减消融组为 {100 * (reference - ablated):+.2f} 个百分点。")
    report = [
        "# CKK 产科离线探索性实验", "",
        "知识条目经机器对照指南初审。样本为合成病例与咨询，抽取输入包含同一指南条款的不同表达。",
        "统计区间以题目为重采样单位，同类题目和同源抽取片段存在相关性。"
        "配对检验采用未校正的双侧 p 值，分层和多指标比较作探索性解读。", "",
        "## 运行配置与审计", "", "```json", json.dumps(metadata, ensure_ascii=False, indent=2), "```", "",
        f"Bootstrap 使用 {B} 次重采样，随机种子 {SEED}。比率按分子和分母重算，"
        "无可评估分母时标记 NA。抽取动作按编码或归一化文本匹配。",
        "延迟取运行时观察值，命中缓存的请求也计入模型原始 Token 数。", "",
    ]
    if metadata.get("retained_traces"):
        report.extend(["本次为局部重跑。保留组的生成模型及原始运行指纹见 retained_traces。"
                       "对生成模型不同的组别仅汇报描述性结果，不计算配对显著性。", ""])
    report.extend([
        "Evidence Recall@5 对 CKK 组按生成模型看到的前五项证据计算，并纳入该位置随附展示的冲突备选。"
        "文档 RAG 组按前五个文档块覆盖的条目计算。MRR 仍按折叠前的排序计算。",
        "配对 p 值标为 NA 表示该指标未定义或两个组无共同可评估题目。", "",
    ])
    for title, table in zip(("抽取与脏数据校验", "临床总体与消融", "临床亚组", "患者双层表达"), tables):
        report.extend([f"## {title}", "", _markdown(table), ""])
    report.extend(["## 各消融组差值", "", *effects, "", "## 逐题案例", "", _examples(traces)])
    atomic_write(RESULTS / "experiment_report.md", "\n".join(report) + "\n")


def same_generation_model(metadata, experiment, group):
    retained = metadata.get("retained_traces", {}).get(trace_path(experiment, group).name)
    return retained is None or retained["model"] == metadata["models"]["main"]


if __name__ == "__main__":
    summarize()
