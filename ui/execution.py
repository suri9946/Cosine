"""Run the existing COSIN orchestrator with a wall-clock deadline in Streamlit.

Provider sockets, model calls and native libraries can block beyond individual
timeouts. A thread cannot cancel those calls. Only the per-submission Python
process is stopped on expiry, never the Streamlit server or Ollama service.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
_ACTIVE = threading.Lock()


def _worker():
    from agents.orchestrator import ResearchOrchestrator, _plain

    request = json.loads(sys.stdin.buffer.readline())
    def emit(**data):
        print(json.dumps(data, ensure_ascii=True), flush=True)

    def progress(stage, status, details=None):
        emit(stage=stage, status=status, details=_plain(details) if details else {})

    try:
        engine = ResearchOrchestrator(top_k=request["top_k"], audit_dir=request["audit_dir"])
        engine.retriever.research_agent.on_activity = lambda name: emit(activity=name)
        engine.retriever.load_documents()
        run = engine.run(request["question"], on_progress=progress)
        emit(result=run.request_id)
    except Exception as error:
        emit(error=type(error).__name__)


def _read_events(stream, events):
    try:
        for line in stream:
            try:
                message = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if isinstance(message, dict):
                events.put(message)
    finally:
        events.put({"error": "WorkerExited"})


def _failure(audit_dir, question, stage, reason, elapsed, history, timings):
    run_id = uuid.uuid4().hex
    path = audit_dir / f"{run_id}.json"
    status = "TIMEOUT" if reason == "DeadlineExceeded" else "FAILED"
    run = {
        "request_id": run_id, "question": question, "workflow": history.get("workflow"),
        "compound_name": history.get("compound_name", ""), "answer": "",
        "created_at": datetime.now(timezone.utc).isoformat(), "schema_version": "cosin.research-run.v1",
        "status": status, "final_execution_status": status, "actual_answer_approved": False,
        "technical_execution_failure": True, "abstained": False,
        "scientific_verdict": "NOT_EVALUABLE", "administrative_decision": "NOT_EVALUABLE",
        "execution_diagnostics": {"pipeline_completed": False, "failed_stage": stage,
                                  "last_operation": history.get("activity")},
        "stage_errors": {stage: reason}, "stage_timings_ms": {**timings, "total": round(elapsed * 1000)},
        "execution_path": [*history["path"], {"stage": stage, "status": "failed", "error": reason}],
        "audit_path": str(path),
    }
    audit_dir.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)
    return run


def run_interactive(question, on_progress, on_tick, *, top_k=5, audit_dir=None, total_seconds=None):
    from agents.agent1_tools import ToolBudgets
    audit_dir = Path(audit_dir or ROOT / "data/processed/runs").resolve()
    total = float(os.getenv("COSIN_UI_MAX_SECONDS", "720")) if total_seconds is None else total_seconds
    retrieval = ToolBudgets.from_env().max_total_seconds
    if not all(math.isfinite(n) and n > 0 for n in (total, retrieval)):
        raise ValueError("Execution deadlines must be finite positive seconds.")
    if not _ACTIVE.acquire(blocking=False):
        raise RuntimeError("Another COSIN submission is running. This question was not submitted.")
    worker = None
    start = stage_start = time.monotonic()
    stage = "initialization"
    history = {"path": []}
    timings = {}
    events = queue.SimpleQueue()
    try:
        worker = subprocess.Popen(
            [sys.executable, "-m", "ui.execution"], cwd=ROOT,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        threading.Thread(target=_read_events, args=(worker.stdout, events), daemon=True).start()
        with worker.stdin:
            worker.stdin.write((json.dumps({"question": question, "top_k": top_k,
                                            "audit_dir": str(audit_dir)}) + "\n").encode())
        while True:
            now = time.monotonic()
            left = total - (now - start)
            if stage == "agent1":
                left = min(left, retrieval - (now - stage_start))
            if left <= 0:
                reason = "DeadlineExceeded"
                break
            try:
                event = events.get(timeout=min(left, 1.0))
            except queue.Empty:
                operation = history.get("activity")
                label = f"{stage} · {operation.replace('_', ' ')}" if operation else stage
                on_tick(label, time.monotonic() - start, time.monotonic() - stage_start, max(0, left - 1))
                continue
            if "activity" in event:
                history["activity"] = event["activity"]
                continue
            if "result" in event:
                run_id = uuid.UUID(event["result"]).hex
                result = json.loads((audit_dir / f"{run_id}.json").read_text(encoding="utf-8"))
                if result["request_id"] != run_id or result["question"] != question:
                    raise RuntimeError("Saved result does not match this submission.")
                return result
            if "error" in event:
                reason = event["error"]
                break
            if "stage" not in event:
                continue
            details = event["details"]
            if event["stage"] != stage:
                history.pop("activity", None)
                stage_start = time.monotonic()
            stage = event["stage"]
            if stage == "agent0" and event["status"] == "completed":
                history.update(workflow=details.get("workflow"), compound_name=details.get("compound_name"))
            if event["status"] != "running":
                history["path"].append({"stage": stage, "status": event["status"]})
            if "timing_ms" in details:
                timings[stage] = details["timing_ms"]
            on_progress(stage, event["status"], details)
        timings[stage] = round((time.monotonic() - stage_start) * 1000)
        result = _failure(audit_dir, question, stage, reason, time.monotonic() - start, history, timings)
        on_progress(stage, "failed", {"error": reason, "timing_ms": timings[stage]})
        return result
    finally:
        try:
            if worker is not None:
                if worker.poll() is None:
                    worker.terminate()
                worker.wait(timeout=5)
                worker.stdout.close()
        finally:
            _ACTIVE.release()


if __name__ == "__main__":
    _worker()
