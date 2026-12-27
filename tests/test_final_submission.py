import json
import csv
from types import SimpleNamespace
from unittest.mock import Mock
import uuid
import zipfile
from pathlib import Path

from agents.build_final_submission import OUT, _write_dashboard, calculate_operational_metrics, collect_runs, build
from agents.run_final_experiments import estimate_remaining_blocks, matched_blocks, remaining_configs, within_budget
from ui.results_dashboard import load_saved_runs


def test_latest_q003_historical_record_is_parsed_as_nontruncated_safe_abstention():
    rows = collect_runs()
    latest = next(row for row in reversed(rows) if row["experiment_id"].endswith("20261226T121204Z_5446b33b"))
    assert latest["case_id"] == "Q003"
    assert latest["final_status"] == "ABSTAIN"
    assert latest["scientific_verdict"] == "NOT_EVALUABLE"
    assert latest["technical_failure"] is True
    assert latest["agent2_truncated"] is False
    assert latest["agent1_model_calls"] == 4
    assert latest["agent1_invalid_actions"] == 3


def test_matched_block_and_resume_helpers_preserve_incomplete_conditions():
    blocks = matched_blocks(["Q001", "Q003"], ["B1", "B2", "B6"])
    assert blocks[0]["configurations"] == ["B1", "B2", "B6"]
    assert remaining_configs("Q001", ["B1", "B2", "B6"], {("Q001", "B1")}) == ["B2", "B6"]
    assert estimate_remaining_blocks(remaining_seconds=900, seconds_per_block=300) == 3
    assert estimate_remaining_blocks(remaining_seconds=900, seconds_per_block=0) is None
    assert within_budget(elapsed_seconds=4, budget_seconds=5) is True
    assert within_budget(elapsed_seconds=5, budget_seconds=5) is False


def test_empty_offline_dashboard_renders_without_crash():
    output_dir = Path(__file__).resolve().parents[1] / "reports" / "test_artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"dashboard_{uuid.uuid4().hex}.html"
    try:
        _write_dashboard([], path)
        text = path.read_text(encoding="utf-8")
        assert "Scientific validation unavailable" in text
        assert "N/A" in text
        assert "const DATA=[]" in text
    finally:
        path.unlink(missing_ok=True)


def test_missing_metric_labels_remain_not_evaluable_not_zero():
    rows = [{"final_status": None, "technical_failure": None, "degraded_execution": None,
             "timeout": None, "agent1_fallback": None, "answer": "", "abstained": None,
             "total_seconds": None, "evidence_records": 0, "traceable_records": 0}]
    metrics = {x["metric"]: x for x in calculate_operational_metrics(rows)}
    assert metrics["technical_failure_rate"]["value"] == "NOT_EVALUABLE"
    assert metrics["degraded_execution_rate"]["value"] == "NOT_EVALUABLE"
    assert metrics["scientific_accuracy"]["value"] == "NOT_EVALUABLE"
    assert metrics["p95_latency"]["value"] == "NOT_EVALUABLE"
    assert metrics["response_generation_rate"]["value"] == 0


def test_streamlit_dashboard_data_loader_returns_saved_runs():
    rows = load_saved_runs()
    assert rows
    assert any(r["case_id"] == "Q001" for r in rows)
    assert any(r["case_id"] == "Q003" for r in rows)


def test_export_generation_creates_csv_html_xlsx_and_manifests(tmp_path):
    result = build(output_root=tmp_path)
    assert result == tmp_path / OUT.name
    assert (tmp_path / "FINAL_SUBMISSION.zip").is_file()
    assert (tmp_path / "reports" / "final_results_dashboard.html").is_file()
    _assert_export_contents(result)


def _assert_export_contents(OUT):
    assert (OUT / "01_RESULTS" / "query_wise_results.csv").exists()
    assert (OUT / "03_DASHBOARD" / "index.html").exists()
    assert (OUT / "02_GRAPHS" / "historical_latency.png").exists()
    assert (OUT / "02_GRAPHS" / "historical_latency.svg").exists()
    workbook = OUT / "01_RESULTS" / "experimental_results.xlsx"
    with zipfile.ZipFile(workbook) as z:
        assert z.testzip() is None
        assert "xl/workbook.xml" in z.namelist()
        assert "xl/charts/chart1.xml" in z.namelist()
        for name in z.namelist():
            if name.endswith(".xml"):
                import xml.etree.ElementTree as ET
                ET.fromstring(z.read(name))
        failure_sheet = z.read("xl/worksheets/sheet9.xml").decode("utf-8")
        assert "conditionalFormatting" in failure_sheet
    manifest = json.loads((OUT / "06_AUDIT" / "experiment_manifest.json").read_text(encoding="utf-8"))
    assert manifest["scientific_label_status"].startswith("UNREVIEWED")
    with (OUT / "01_RESULTS" / "agent_performance.csv").open(encoding="utf-8-sig") as file:
        stages = list(csv.DictReader(file))
    latest = [row for row in stages if row["experiment_id"].endswith("20261226T121204Z_5446b33b")]
    statuses = {row["agent"]:row["execution_status"] for row in latest}
    assert statuses["agent0"] == "COMPLETED"
    assert statuses["agent1"] == "COMPLETED"
    assert statuses["agent4"] == "SKIPPED"
    html = (OUT / "03_DASHBOARD" / "index.html").read_text(encoding="utf-8")
    assert "ex.add(new Option('All',''))" in html
    assert "Agent 4 was skipped." not in html
    assert "Records with identifiers or URLs" in html


def test_frozen_baseline_with_missing_snapshot_never_calls_model(tmp_path, monkeypatch):
    from agents import run_final_experiments as runner
    client = Mock()
    monkeypatch.setattr(runner, "OllamaClient", lambda **kwargs: client)
    monkeypatch.setattr(runner, "_current_source_hash", lambda: "unit-test")
    monkeypatch.setattr(runner, "_audit_for_case", lambda qid: (None, None))
    path = tmp_path / "result.json"
    runner._worker("B2", {"case_id": "q", "query": "offline"}, "FROZEN_EVIDENCE_REPLAY", 1, path)
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["status"] == "FAILED"
    assert result["technical_failure"] is True
    assert not runner._usable_result(result)
    client.chat.assert_not_called()
    client.require_model.assert_not_called()


def test_pilot_preserves_orchestrator_failure_even_when_draft_present(tmp_path, monkeypatch):
    from agents import run_final_experiments as runner
    from agents import orchestrator
    engine = Mock()
    engine.run.return_value = SimpleNamespace(
        status="FAILED", final_execution_status="FAILED", answer="Unapproved draft", evidence=[],
        scientific_verdict="NOT_EVALUABLE", administrative_decision="NOT_EVALUABLE",
        actual_answer_approved=False, abstained=False, technical_execution_failure=True,
        stage_timings_ms={}, execution_path=[], source_status={}, evidence_package=None,
        interpretation=None, verification=None, judgment=None)
    monkeypatch.setattr(runner, "OllamaClient", lambda **kwargs: Mock())
    monkeypatch.setattr(orchestrator, "ResearchOrchestrator", lambda **kwargs: engine)
    monkeypatch.setattr(runner, "_current_source_hash", lambda: "unit-test")
    path = tmp_path / "result.json"
    runner._worker("B6", {"case_id": "q", "query": "offline"}, "LIVE", 1, path)
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["errors"] == []
    assert result["status"] == "FAILED"
    assert result["technical_failure"] is True
    assert not runner._usable_result(result)
    assert not runner._usable_result({"status": "NOT_IMPLEMENTED", "technical_failure": False})
    assert runner._usable_result({"status": "ABSTAIN", "technical_failure": False})


def test_incompatible_pilot_resume_preserves_checkpoint(tmp_path, monkeypatch):
    from agents import run_final_experiments as runner
    import pytest
    path = tmp_path / "checkpoint.json"
    original = '{"invariants":{"mode":"FROZEN_EVIDENCE_REPLAY"}}'
    path.write_text(original, encoding="utf-8")
    monkeypatch.setattr(runner, "_current_source_hash", lambda: "unit-test")
    monkeypatch.setattr(runner, "_provider_preflight", lambda: pytest.fail("unexpected network probe"))
    with pytest.raises(ValueError, match="Incompatible"):
        runner.main(["--resume", str(tmp_path)])
    assert path.read_text(encoding="utf-8") == original
