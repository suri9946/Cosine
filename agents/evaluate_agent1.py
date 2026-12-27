"""Evaluate the fixed paracetamol retrieval slice from live evidence or a frozen snapshot.

Retrieval relevance and provenance are measured only; no scientific truth label is inferred.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents.knowledge_agent import KnowledgeAgent

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "data" / "evaluation" / "paracetamol_agent1_benchmark.json"
SNAPSHOT_SCHEMA = "cosin.agent1-evidence-snapshot.v1"


def _read_snapshot(path: Path, benchmark: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], str]:
    raw = path.read_bytes()
    snapshot = json.loads(raw.decode("utf-8"))
    if snapshot.get("schema_version") != SNAPSHOT_SCHEMA:
        raise ValueError(f"Unsupported evidence snapshot schema: {path}")
    if snapshot.get("benchmark_id") != benchmark.get("benchmark_id"):
        raise ValueError("Evidence snapshot benchmark_id does not match the benchmark")
    cases = snapshot.get("cases")
    if not isinstance(cases, list):
        raise ValueError("Evidence snapshot must contain a cases list")
    mapping: dict[str, dict[str, Any]] = {}
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("case_id"), str):
            raise ValueError("Each evidence snapshot case must have a case_id")
        if case["case_id"] in mapping:
            raise ValueError(f"Duplicate snapshot case: {case['case_id']}")
        evidence = case.get("results")
        if not isinstance(evidence, list) or any(not isinstance(item, dict) for item in evidence):
            raise ValueError(f"Snapshot results for {case['case_id']} must be a list of evidence objects")
        if len(evidence) > 5:
            raise ValueError(f"Snapshot results for {case['case_id']} exceed the top-five evaluation cutoff")
        status = case.get("assessment_status")
        direct_count = case.get("direct_candidate_count")
        if not isinstance(status, str) or not status:
            raise ValueError(f"Snapshot assessment_status for {case['case_id']} is required")
        if direct_count is not None and (not isinstance(direct_count, int) or isinstance(direct_count, bool) or direct_count < 0):
            raise ValueError(f"Snapshot direct_candidate_count for {case['case_id']} must be null or a non-negative integer")
        provider_status = case.get("provider_status", {})
        provider_timings = case.get("provider_timings", [])
        adapter_errors = case.get("adapter_errors", {})
        if not isinstance(provider_status, dict) or not isinstance(provider_timings, list) or not isinstance(adapter_errors, dict):
            raise ValueError(f"Snapshot provider metadata for {case['case_id']} is malformed")
        mapping[case["case_id"]] = {
            "results": evidence, "assessment_status": status,
            "direct_candidate_count": direct_count,
            "provider_status": provider_status, "provider_timings": provider_timings,
            "adapter_errors": adapter_errors,
        }
    needed = {case["id"] for case in benchmark["cases"]}
    if set(mapping) != needed:
        raise ValueError("Evidence snapshot must contain exactly the benchmark case IDs")
    return mapping, hashlib.sha256(raw).hexdigest()


def _reproducibility_metadata(benchmark_sha256: str, *, mode: str, elapsed_seconds: float) -> dict[str, Any]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                                 capture_output=True, text=True, timeout=5).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT,
                                check=True, capture_output=True, text=True, timeout=5).stdout
        dirty = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = None, None
    dependencies: dict[str, Any] = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        package = line.split("#", 1)[0].strip()
        if not package:
            continue
        name, _, declared = package.partition("==")
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        dependencies[name] = {"declared": declared or None, "installed": installed}
    source_hasher = hashlib.sha256()
    source_files = [
        path for directory in (ROOT / "agents", ROOT / "tests", ROOT / "data" / "evaluation")
        for path in directory.rglob("*") if path.is_file() and path.suffix in {".py", ".json"}
    ]
    source_files.extend(ROOT / name for name in (
        "requirements.txt", "README.md", "ARCHITECTURE.md", "EVALUATION_METHODOLOGY.md",
        "BENCHMARK_RESULTS.md", "ABLATION_RESULTS.md", "REPRODUCIBILITY.md",
    ) if (ROOT / name).is_file())
    for path in sorted(source_files):
        relative = path.relative_to(ROOT).as_posix().encode("utf-8")
        source_hasher.update(len(relative).to_bytes(4, "big"))
        source_hasher.update(relative)
        source_hasher.update(path.read_bytes())
    return {
        "git_commit": commit, "git_worktree_dirty": dirty,
        "source_snapshot_sha256": source_hasher.hexdigest(),
        "python_version": sys.version, "platform": platform.platform(),
        "dependency_versions": dependencies, "dataset_sha256": benchmark_sha256,
        "experiment_configuration": {"benchmark_id": "best-life-agent1-paracetamol-v1", "top_k": 5, "seed": None},
        "random_seeds": {"python": None, "retrieval": None},
        "models": {"agent1": "KnowledgeAgent deterministic retrieval path; no model invoked", "model_digest": "NOT_APPLICABLE"},
        "prompt_versions": "NOT_APPLICABLE; no model prompts are used by this retrieval evaluator",
        "hardware": {"machine": platform.machine(), "processor": platform.processor() or None,
                     "logical_cpu_count": os.cpu_count(), "gpu": "NOT_QUERIED"},
        "evaluation_mode": mode, "execution_time_seconds": round(elapsed_seconds, 6),
        "provider_availability": "RECORDED_PER_CASE_IN_PROVIDER_STATUS",
    }


def evaluate(
    agent: KnowledgeAgent | None = None,
    *,
    snapshot_path: str | Path | None = None,
) -> dict[str, Any]:
    benchmark_bytes = BENCHMARK.read_bytes()
    benchmark = json.loads(benchmark_bytes.decode("utf-8"))
    frozen: dict[str, dict[str, Any]] | None = None
    snapshot_sha256: str | None = None
    if snapshot_path is not None:
        frozen, snapshot_sha256 = _read_snapshot(Path(snapshot_path), benchmark)
    elif agent is None:
        agent = KnowledgeAgent()

    evaluation_started = time.perf_counter()
    results: list[dict[str, Any]] = []
    snapshot_cases: list[dict[str, Any]] = []
    for case in benchmark["cases"]:
        if frozen is not None:
            snapshot_case = frozen[case["id"]]
            retrieved = snapshot_case["results"]
            assessment_status = snapshot_case["assessment_status"]
            direct_count = snapshot_case["direct_candidate_count"]
            provider_status = snapshot_case["provider_status"]
            provider_timings = snapshot_case["provider_timings"]
            adapter_errors = snapshot_case["adapter_errors"]
        else:
            assert agent is not None
            retrieved = agent.search(case["question"], top_k=5)
            assessment = agent.assess_evidence(case["question"], retrieved)
            assessment_status = str(assessment["status"])
            direct_count = assessment.get("direct_candidates")
            if direct_count is not None:
                direct_count = int(direct_count)
            last_result = getattr(agent, "_last_retrieval", None)
            provider_status = dict(getattr(last_result, "source_status", {}) or {})
            provider_timings = list(getattr(last_result, "provider_timings", []) or [])
            adapter_errors = dict(getattr(last_result, "adapter_errors", {}) or {})

        expected_path = case.get("expected_path_contains", "")
        expected_hit = next((i for i, item in enumerate(retrieved, start=1)
                             if expected_path and expected_path.casefold() in str(item.get("source_path", "")).casefold()), None)
        expected_page = case.get("expected_page")
        expected_page_hit = next((i for i, item in enumerate(retrieved, start=1)
                                  if expected_path and expected_path.casefold() in str(item.get("source_path", "")).casefold()
                                  and expected_page is not None and item.get("page") == expected_page), None)
        terms = case.get("expected_terms", [])
        term_matches = [term for term in terms
                        if any(str(term).casefold() in str(item.get("text", item.get("content", ""))).casefold()
                               for item in retrieved)]
        traceable = all(bool(item.get("source_id")) and bool(item.get("source_path"))
                        and bool(item.get("evidence_id"))
                        and (item.get("page") is not None or bool(item.get("section")))
                        for item in retrieved)
        row = {
            "case_id": case["id"], "topic": case["topic"],
            "answer_present": case["answer_present"], "expected_page": expected_page,
            "expected_source_rank": expected_hit,
            "expected_source_page_rank": expected_page_hit,
            "retrieval_relevant": bool(term_matches), "matched_expected_terms": term_matches,
            "traceability_complete": traceable,
            "assessment_status": assessment_status,
            "direct_candidate_count": direct_count,
            "provider_status": provider_status, "provider_timings": provider_timings,
            "adapter_errors": adapter_errors,
            "results": retrieved,
        }
        results.append(row)
        snapshot_cases.append({
            "case_id": case["id"], "assessment_status": assessment_status,
            "direct_candidate_count": direct_count, "provider_status": provider_status,
            "provider_timings": provider_timings, "adapter_errors": adapter_errors,
            "results": retrieved,
        })

    mode = "FROZEN_SNAPSHOT" if frozen is not None else "LIVE_RETRIEVAL"
    elapsed = time.perf_counter() - evaluation_started
    present = [row for row in results if row["answer_present"]]
    absent = [row for row in results if not row["answer_present"]]
    known_absent_candidate_counts = [row["direct_candidate_count"] for row in absent
                                     if row["direct_candidate_count"] is not None]
    pages = [row for row in present if row["expected_page"] is not None]
    report = {
        "benchmark_id": benchmark["benchmark_id"],
        "benchmark_sha256": hashlib.sha256(benchmark_bytes).hexdigest(),
        "scope": benchmark["scope"],
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_mode": mode,
        "reproducibility": _reproducibility_metadata(
            hashlib.sha256(benchmark_bytes).hexdigest(), mode=mode, elapsed_seconds=elapsed,
        ),
        "evidence_snapshot_sha256": snapshot_sha256,
        "metrics": {
            "present_case_relevance_at_5": sum(row["retrieval_relevant"] for row in present) / len(present) if present else None,
            "present_case_relevance_denominator": len(present),
            "expected_source_recall_at_5": sum(row["expected_source_rank"] is not None for row in present) / len(present) if present else None,
            "expected_source_recall_denominator": len(present),
            "gold_source_page_recall_at_5": sum(row["expected_source_page_rank"] is not None for row in pages) / len(pages) if pages else None,
            "gold_source_page_recall_denominator": len(pages),
            "traceability_rate": sum(row["traceability_complete"] for row in results) / len(results) if results else None,
            "traceability_denominator": len(results),
            "absent_cases_marked_insufficient": sum(row["assessment_status"] == "INSUFFICIENT_EVIDENCE" for row in absent) / len(absent) if absent else None,
            "absent_cases_denominator": len(absent),
            "absent_cases_with_direct_candidates": (
                sum(value > 0 for value in known_absent_candidate_counts)
                if len(known_absent_candidate_counts) == len(absent) else None
            ),
            "absent_cases_with_direct_candidates_known_denominator": len(known_absent_candidate_counts),
        },
        "scientific_accuracy_assessed": False,
        "cases": results,
    }
    if frozen is None:
        report["evidence_snapshot"] = {"schema_version": SNAPSHOT_SCHEMA, "benchmark_id": benchmark["benchmark_id"], "cases": snapshot_cases}
    return report


def _unique_path(directory: Path, stem: str, suffix: str = ".json") -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"{stem}_{stamp}_{uuid.uuid4().hex[:8]}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Evaluate an offline frozen evidence snapshot")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data" / "processed" / "evaluations" / "agent1")
    args = parser.parse_args(argv)
    report = evaluate(snapshot_path=args.snapshot)
    report_path = _unique_path(args.output_root, "agent1_evaluation")
    snapshot_path: Path | None = None
    if "evidence_snapshot" in report:
        snapshot_path = _unique_path(args.output_root, "agent1_evidence_snapshot")
        snapshot_path.write_text(json.dumps(report.pop("evidence_snapshot"), ensure_ascii=False, indent=2), encoding="utf-8")
        report["evidence_snapshot_path"] = str(snapshot_path)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "snapshot": str(args.snapshot or snapshot_path), "metrics": report["metrics"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
