"""Refresh only the verifier arms and patient blind ratings, retaining provenance."""

import csv
import io
import re
from pathlib import Path
from shutil import copyfile

from ckk.pack_loader import canonical, read_data

from . import common

_RETAINED_EXP2 = ("B1_Vanilla_LLM", "B2_Naive_Vector_RAG", "B3_Hybrid_Doc_RAG", "A5_CKK_w/o_Verifier")
_RETAINED_EXP3 = ("P1_Vanilla_Patient_LLM", "P2_Clinician_RAG_Direct", "P3_Unconstrained_Rewrite")
_CORE_METRICS = {
    "Clinical_Acc", "Claim_Faithfulness", "RedFlag_Recall", "Contraindication_Recall",
    "Conflict_Handling_Acc", "Abstention_Precision", "Abstention_F1", "Repair_Trigger_Rate",
    "Medical_Consistency_Rate", "Contraindication_Preservation_Rate", "Patient_RedFlag_Completeness",
    "Avg_Sentence_Len", "Unexplained_Jargon_Rate", "Accuracy", "Comprehensibility", "Actionability",
}


def _retain(baseline, previous, current):
    from .run_exp1_extraction import GROUPS, NEGATIVE_GROUP

    retained = {}
    groups = {"exp1": (*GROUPS, NEGATIVE_GROUP), "exp2": _RETAINED_EXP2, "exp3": _RETAINED_EXP3}
    for experiment, names in groups.items():
        for group in names:
            target = common.trace_path(experiment, group)
            source = baseline / "traces" / target.name
            digest = common.file_sha256(source)
            provenance = previous.get("retained_traces", {}).get(target.name)
            if provenance and provenance["sha256"] != digest:
                raise ValueError(f"Baseline trace changed: {source}")
            retained[target.name] = {
                "run_id": provenance["run_id"] if provenance else previous["run_id"],
                "model": provenance["model"] if provenance else previous["models"]["main"],
                "sha256": digest,
            }
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file() or common.file_sha256(target) != digest:
                copyfile(source, target)
    current.update(retained_traces=retained, previous_run_id=previous["run_id"],
                   previous_main_model=previous["models"]["main"])
    common.atomic_write(common.RESULTS / "run_metadata.json", canonical(current) + "\n")


def _metrics(directory: Path):
    for filename in ("table2_exp2_main_and_ablation.csv", "table4_exp3_patient_dual_layer.csv"):
        with (directory / "tables" / filename).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["subgroup"] != "all" or row["metric"] not in _CORE_METRICS:
                    continue
                if row["group"] not in {*_RETAINED_EXP3, *_RETAINED_EXP2}:
                    yield (row["group"], row["metric"]), row["mean_95_ci"]


def _compare(baseline, output):
    original = dict(_metrics(baseline))
    data = io.StringIO(newline="")
    writer = csv.writer(data)
    writer.writerow(["group", "metric", "before_mean_95_ci", "after_mean_95_ci", "delta"])
    lines = ["## 守门员升级前后对照", "",
             "数值来自两轮真实逐题轨迹。若主模型不同，差值同时包含模型与守门员改动的影响。", "",
             "| 组别 | 指标 | 修复前 | 修复后 | 后−前 |", "|---|---|---|---|---:|"]
    for (group, metric), after in _metrics(output):
        before = original.get((group, metric), "NA")
        points = [re.match(r"-?\d+(?:\.\d+)?", value) for value in (before, after)]
        delta = f"{float(points[1][0]) - float(points[0][0]):+.4f}" if all(points) else ""
        writer.writerow([group, metric, before, after, delta])
        if group in {"CKK_Full", "P4_CKK_Dual_Layer"}:
            lines.append(f"| {group} | {metric} | {before} | {after} | {delta} |")
    common.atomic_write(output / "tables" / "before_after_guardrails.csv", "\ufeff" + data.getvalue())
    report = output / "experiment_report.md"
    common.atomic_write(report, report.read_text(encoding="utf-8").rstrip() + "\n\n" + "\n".join(lines) + "\n")


def run():
    root = common.ROOT.resolve()
    baseline = (root / "results").resolve()
    if baseline != root / "results":
        raise ValueError("The results directory must be inside the workspace")
    metadata_file = baseline / "run_metadata.json"
    previous = read_data(metadata_file)
    baseline_digest = common.file_sha256(metadata_file)
    stage_parent = (root / ".cache" / "guardrail_reruns").resolve()
    if not stage_parent.is_relative_to(root):
        raise ValueError("The staging directory must be inside the workspace")
    stage = stage_parent / f"pending-{previous['run_id'][:16]}"
    archive = stage_parent / f"original-{previous['run_id'][:16]}"
    if archive.exists() or stage.resolve() != stage:
        raise ValueError("The expected archive or staging path is unavailable")

    common.RESULTS = stage
    from . import run_exp2_cdss_ablation, run_exp3_patient_dual
    from benchmarks.metrics import summarize

    session = common.initialize()
    current = read_data(stage / "run_metadata.json")
    if current["datasets"] != previous["datasets"] or current["knowledge_packs"] != previous["knowledge_packs"]:
        raise ValueError("The benchmark inputs or knowledge packs changed since the baseline")
    _retain(baseline, previous, current)
    run_exp2_cdss_ablation.run(session)
    run_exp3_patient_dual.run(session)
    summarize.summarize()
    _compare(baseline, stage)

    if common.file_sha256(metadata_file) != baseline_digest:
        raise ValueError("The published run changed during the refresh")
    baseline.rename(archive)
    try:
        stage.rename(baseline)
    except OSError:
        archive.rename(baseline)
        raise
    print(f"Updated results: {baseline}\nPrevious results: {archive}")


if __name__ == "__main__":
    run()
