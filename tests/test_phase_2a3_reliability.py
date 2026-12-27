import json
from pathlib import Path

from agents.agent1_coverage import QueryContext, assess_study_evidence, evaluate_coverage
from agents.evaluation_metrics import operational_answer_metrics
from agents.literature_verification_agent import ClaimVerification, verification_metrics
from agents.retrieval.source_record import make_source_record
from agents.provider_errors import provider_exception_details
import requests


def comparison_context():
    return QueryContext(
        question="Compare Device A and Device B for throughput.",
        compounds=("Device A", "Device B"),
        aliases={"Device A": ("device a",), "Device B": ("device b",)},
        endpoints=("throughput",),
        comparison=True,
        needs_contradictory_search=True,
    )


def study(content, title="A comparison of Device A and Device B"):
    return make_source_record(
        provider="pubmed",
        source_url="https://example.org/study",
        title=title,
        content=content,
        compound_name="Device A",
        relevance_category="INDIRECT_MECHANISTIC_EVIDENCE",
        experimental_model="bench test",
    )


def identity():
    return {
        "Device A": {"pubchem": {"found": True}},
        "Device B": {"pubchem": {"found": True}},
    }


def test_objective_and_background_co_mentions_do_not_satisfy_comparison():
    ctx = comparison_context()
    record = study(
        "OBJECTIVE: Compare Device A and Device B for throughput. "
        "METHODS: Operators tested both systems. "
        "RESULTS: Device A completed 10 jobs; Device B completed 8 jobs."
    )

    assessment = assess_study_evidence(record, ctx)
    coverage = evaluate_coverage([record], ctx, identity=identity(), searches_done={"contradictory"})

    assert assessment["classification"] == "STUDY_OBJECTIVE"
    assert coverage.coverage.requirement_status["comparative_evidence"] == "NOT_MET"
    assert coverage.coverage.sufficiency_status != "SUFFICIENT"


def test_separate_individual_findings_do_not_satisfy_comparative_endpoint():
    ctx = comparison_context()
    record_a = study("RESULTS: Device A improved throughput by 12%.", "Device A throughput study")
    record_b = study("RESULTS: Device B improved throughput by 8%.", "Device B throughput study")

    coverage = evaluate_coverage(
        [record_a, record_b], ctx, identity=identity(), searches_done={"contradictory"}
    )

    assert coverage.coverage.requirement_status["comparative_evidence"] == "NOT_MET"
    assert coverage.coverage.sufficiency_status != "SUFFICIENT"


def test_explicit_reported_comparative_finding_can_satisfy_comparison():
    ctx = comparison_context()
    record = study(
        "OBJECTIVE: Compare two systems. "
        "METHODS: A controlled bench test was performed. "
        "RESULTS: Both Device A and Device B improved throughput, with Device A 12% faster than Device B. "
        "Operators repeated the measurements under the same conditions across multiple bench trials, "
        "recording throughput for each system and comparing the observed performance under the protocol."
    )

    coverage = evaluate_coverage([record], ctx, identity=identity(), searches_done={"contradictory"})

    assert coverage.coverage.requirement_status["comparative_evidence"] == "MET"
    assert coverage.coverage.requirement_status["endpoint_relevance"] == "MET"
    assert coverage.coverage.sufficiency_status == "SUFFICIENT"


def test_historical_execution_files_are_read_only_replay_inputs():
    root = Path(__file__).resolve().parents[1]
    cases = {
        "Q001": (
            root / "data/processed/evaluations/cosin-research-benchmark-v1_full_cosin_20261226T100113Z_1ddc1352",
            "46cc0d7e1b16430bbac48e13b0dccce7",
        ),
        "Q003": (
            root / "data/processed/evaluations/cosin-research-benchmark-v1_full_cosin_20261226T100421Z_e64f7d1f",
            "6b11c2bccd0d47e2bab8051a5e16ccde",
        ),
    }
    for case_id, (directory, expected_run_id) in cases.items():
        predictions = json.loads((directory / "predictions.json").read_text(encoding="utf-8"))
        prediction = next(item for item in predictions["predictions"] if item["case_id"] == case_id)
        audit = json.loads((directory / "runs" / f"{expected_run_id}.json").read_text(encoding="utf-8"))
        assert prediction["run_id"] == expected_run_id
        assert audit["request_id"] == expected_run_id
        assert audit["final_execution_status"] == prediction["final_execution_status"]


def test_q003_historical_records_do_not_replay_as_direct_comparative_endpoint_findings():
    root = Path(__file__).resolve().parents[1]
    directory = root / "data/processed/evaluations/cosin-research-benchmark-v1_full_cosin_20261226T100421Z_e64f7d1f"
    audit = json.loads(
        (directory / "runs/6b11c2bccd0d47e2bab8051a5e16ccde.json").read_text(encoding="utf-8")
    )
    ctx = QueryContext(
        question="Compare aspirin and triflusal for anti-inflammatory activity.",
        compounds=("aspirin", "triflusal"),
        aliases={"aspirin": ("aspirin", "acetylsalicylic acid"), "triflusal": ("triflusal",)},
        endpoints=("anti-inflammatory activity",),
        comparison=True,
    )
    assessments = [
        assess_study_evidence(
            make_source_record(
                provider=item["provider"],
                source_url=item["source_url"],
                title=item["source_title"],
                content=item["text"],
                compound_name=item["compound_name"],
            ),
            ctx,
        )
        for item in audit["evidence"]
    ]

    assert len(assessments) == 8
    assert not any(item["classification"] == "DIRECT_COMPARATIVE_FINDING" for item in assessments)


def test_agent3_metrics_do_not_call_processed_paths_verified():
    rows = [
        ClaimVerification("c1", "RECORDS_FOUND", "q", [{"id": "r1"}], {},
                          supporting_records=[{"id": "r1"}]),
        ClaimVerification("c2", "SEARCH_FAILED", "q", [], {"pubmed": "ConnectionError"}),
    ]
    metrics = verification_metrics(["c1", "c2"], rows, [])
    assert metrics["claim_processing_coverage"]["value"] == 1.0
    assert metrics["claim_search_completion"]["value"] == 0.5
    assert metrics["claims_with_supporting_evidence"]["value"] == 0.5
    assert metrics["claims_remaining_unassessed"]["value"] == 0.5
    assert metrics["legacy_verified_claims_alias"]["meaning"].startswith("claim paths processed")


def test_formula_completion_rejects_nonformula_error_response():
    metrics = operational_answer_metrics(
        question="What is the molecular formula of an example?",
        answer="Lookup failed. A product label was found.", compound_formula=None,
        evidence_retrieved=True, evidence_relevant=False, technical_failure=True,
        scientific_abstention=False, answer_approved=False,
    )
    assert metrics["response_generated"]["value"] is True
    assert metrics["requested_information_present"]["value"] is False
    assert metrics["question_answered"]["value"] is False
    assert metrics["technical_failure"]["value"] is True


def test_provider_exception_logging_preserves_type_chain_without_secret_text():
    secret = "apikey-SENSITIVE-DO-NOT-LOG"
    exc = requests.ConnectionError(f"failed for token {secret}")
    details = provider_exception_details(exc)
    assert details["category"] == "NETWORK_CONNECTION"
    assert details["exception_chain"] == ["ConnectionError"]
    assert secret not in json.dumps(details)


def test_endpoint_coverage_does_not_overwrite_compound_coverage_list():
    ctx = comparison_context()
    identity = {
        "Device A": {"pubchem": {"found": True}},
        "Device B": {"pubchem": {"found": True}},
    }
    report = evaluate_coverage([], ctx, identity=identity)
    assert report.coverage.compounds_covered == ["Device A", "Device B"]
    assert report.coverage.compounds_missing == []
    assert report.coverage.endpoints_covered == []
