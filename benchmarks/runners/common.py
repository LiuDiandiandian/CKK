"""Shared run configuration and resumable per-item audit storage."""

import hashlib
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from ckk import SEED
from ckk.llm_client import CALL_AUDIT, LLMClient
from ckk.mcp_server import Kernel
from ckk.pack_loader import canonical, read_data

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "benchmarks/datasets"
RESULTS = ROOT / "results"
PACKS = sorted(path.parent for path in ROOT.glob("packs/*/manifest.yaml"))


def dataset(name):
    return read_data(DATASETS / name)


def case_patient_facts(case: dict) -> dict:
    """Give the verifier the observed context without exposing gold or judge labels."""
    return case.get("patient_context") or {}


def atomic_write(path, content):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initialize():
    client = LLMClient(ROOT / ".env")
    try:
        probe = client.probe()
    except Exception as error:
        raise SystemExit(f"API 连通性预检失败，请核对 .env 及服务端配额。{type(error).__name__}: {error}") from None
    kernel = Kernel(PACKS, client=client, research=True)
    metadata = {
        "seed": SEED, "temperature": 0.0, "review_mode": "exploratory_machine_review",
        "eval_date": kernel.eval_date.isoformat(),
        "models": {role: endpoint.model for role, endpoint in client.endpoints.items()},
        "resolved_models": probe, "knowledge_packs": kernel.ckk_kernel_info()["packs"],
        "datasets": {path.name: file_sha256(path) for path in sorted(DATASETS.glob("*.jsonl"))},
        "code": {
            path.relative_to(ROOT).as_posix(): file_sha256(path)
            for folder in (ROOT / "src/ckk", ROOT / "benchmarks")
            for path in sorted(folder.rglob("*.py"))
        },
    }
    run_id = hashlib.sha256(canonical(metadata).encode("utf-8")).hexdigest()
    path = RESULTS / "run_metadata.json"
    if path.is_file():
        prior = read_data(path)
        if prior["run_id"] != run_id:
            changed = {
                name for name in metadata["code"].keys() | prior["code"].keys()
                if metadata["code"].get(name) != prior["code"].get(name)
            }
            retry_files = {"src/ckk/mcp_server.py", "benchmarks/runners/common.py"}
            recovery = prior.get("judge_output_recovery")
            same_inputs = all(prior.get(name) == value for name, value in metadata.items() if name != "code")
            authorized = (
                recovery["updated_code"] == metadata["code"] if recovery else
                os.environ.get("CKK_RESUME_JUDGE_RETRY") == "1"
            )
            if not (same_inputs and changed and changed <= retry_files and authorized):
                raise SystemExit("results 的数据、模型或代码指纹已变化。请先归档既有结果以免混用。")
            if recovery is None:
                prior["judge_output_recovery"] = {
                    "reason": "Retry incomplete judge batches and split only if a second judgment is incomplete",
                    "updated_code": metadata["code"],
                    "original_request_preserved": True,
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                }
                atomic_write(path, canonical(prior) + "\n")
            run_id = prior["run_id"]
    else:
        atomic_write(path, canonical({
            **metadata, "run_id": run_id, "started_at": datetime.now(timezone.utc).isoformat(),
        }) + "\n")
    return client, kernel, run_id


def reuse_trace(experiment, group, cases):
    """Return an explicitly retained trace, after identity and input verification."""
    path = trace_path(experiment, group)
    metadata = read_data(RESULTS / "run_metadata.json")
    retained = metadata.get("retained_traces", {}).get(path.name)
    if retained is None:
        return None
    if file_sha256(path) != retained["sha256"]:
        raise ValueError(f"Retained trace digest mismatch: {path.name}")
    rows = read_data(path)
    if (len(rows) != len(cases) or any(
        row["run_id"] != retained["run_id"] or row["group"] != group
        or row["question_id"] != case.get("question_id", case.get("sample_id"))
        or row["input"] != case for row, case in zip(rows, cases)
    )):
        raise ValueError(f"Retained trace is incompatible with the dataset: {path.name}")
    return rows


def _tracked(function, case, run_id, group):
    audit = []
    token = CALL_AUDIT.set(audit)
    started = perf_counter()
    try:
        row = function(case, group)
    finally:
        CALL_AUDIT.reset(token)
    return {
        "question_id": case.get("question_id", case.get("sample_id")),
        "input": case, "run_id": run_id, "group": group, **row,
        "api_calls": audit, "latency_s": perf_counter() - started,
        "total_tokens": sum(call.get("usage", {}).get("total_tokens", 0) or 0 for call in audit),
        "live_tokens": sum(call.get("usage", {}).get("total_tokens", 0) or 0
                           for call in audit if not call.get("cached")),
    }


def trace_path(experiment, group):
    slug = group.replace("/", "-")
    return RESULTS / "traces" / f"{experiment}_{slug}.jsonl"


def _read_checkpoints(path, id_key, run_id, group):
    completed = {}
    if not path.exists():
        return completed
    with path.open("rb+") as handle:
        while line := handle.readline():
            try:
                row = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                if handle.read(1) or line.endswith(b"\n"):
                    raise ValueError(f"Malformed completed trace record: {path}") from None
                handle.truncate(handle.tell() - len(line))
                break
            key = row["question_id"]
            if key not in id_key or key in completed or row["run_id"] != run_id or row["group"] != group:
                raise ValueError(f"Trace identity mismatch: {path}, {key}")
            if not line.endswith(b"\n"):
                handle.write(b"\n")
            completed[key] = row
    return completed


def run_group(experiment, group, cases, function, run_id):
    path = trace_path(experiment, group)
    path.parent.mkdir(parents=True, exist_ok=True)
    case_map = {case.get("question_id", case.get("sample_id")): case for case in cases}
    if len(case_map) != len(cases) or None in case_map:
        raise ValueError("Dataset case identifiers must be present and unique")
    completed = _read_checkpoints(path, case_map, run_id, group)
    remaining = [case for key, case in case_map.items() if key not in completed]
    concurrency = max(1, int(os.environ.get("CKK_MAX_CONCURRENCY", "6")))
    failures = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool, path.open("a", encoding="utf-8", newline="\n") as output:
        tasks = {pool.submit(_tracked, function, case, run_id, group): case for case in remaining}
        for future in as_completed(tasks):
            try:
                row = future.result()
            except Exception as error:
                failures.append((tasks[future], type(error).__name__, str(error)[:320]))
                if len(failures) >= max(3, concurrency):
                    for pending in tasks:
                        pending.cancel()
                    break
                continue
            key = row["question_id"]
            output.write(canonical(row) + "\n")
            output.flush()
            os.fsync(output.fileno())
            completed[key] = row
            if len(completed) % 10 == 0 or len(completed) == len(cases):
                print(f"{experiment}/{group}: {len(completed)}/{len(cases)}", flush=True)
    if failures:
        case, exception, message = failures[0]
        raise SystemExit(f"{experiment}/{group} 未完成。首个失败 {case.get('question_id', case.get('sample_id'))}: {exception}: {message}")
    if len(completed) != len(cases):
        raise ValueError(f"Incomplete trace: {path}")
    atomic_write(path, "".join(canonical(completed[key]) + "\n" for key in case_map))
    return [completed[key] for key in case_map]


def blind_order(case_id, options):
    shuffle = list(options)
    random.Random(f"{SEED}:{case_id}").shuffle(shuffle)
    return shuffle
