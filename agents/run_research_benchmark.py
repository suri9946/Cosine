"""Run a reproducible COSIN query benchmark without overwriting prior runs.

Default mode only validates and previews the dataset. Live execution requires
--execute and an explicit --limit or --case-id to avoid accidental batch calls.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import hashlib
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from agents.evaluation_metrics import (
    abstention_metrics,
    classification_metrics,
    retrieval_metrics,
)
from agents.ollama_client import AGENT0_MODEL, CHEMLLM_MODEL, JUDGE_MODEL
from agents.research_planner import ScientificResearchPlanner


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "evaluation" / "cosin_research_benchmark_v1.json"
DEFAULT_ABLATIONS = PROJECT_ROOT / "data" / "evaluation" / "cosin_ablation_matrix_v1.json"
SUPPORTED_DATASET_SCHEMA = "cosin.evaluation-dataset.v1"
_REVIEWED_OUTCOMES = {
    "SUPPORTED", "PARTIALLY_SUPPORTED", "CONTRADICTED", "MIXED_EVIDENCE",
    "INSUFFICIENT_EVIDENCE", "NOT_EVALUABLE", "ABSTAIN",
}
_SOURCE_RELEVANCE_LABELS = {
    "RELEVANT", "NOT_RELEVANT", "DIRECT_EVIDENCE", "RELATED_EXPERIMENTAL_EVIDENCE",
    "INDIRECT_EVIDENCE", "BACKGROUND", "IRRELEVANT", "UNCLASSIFIED",
}


class BenchmarkFormatError(ValueError):
    """The benchmark file is malformed or falsely labels unreviewed cases."""


def validate_benchmark_dataset(dataset: Any, *, source_name: str = "<memory>") -> dict[str, Any]:
    """Validate benchmark and annotation contracts without requiring filesystem writes."""
    if not isinstance(dataset, dict) or dataset.get("schema_version") != SUPPORTED_DATASET_SCHEMA:
        raise BenchmarkFormatError(f"Unsupported benchmark schema in {source_name}")
    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise BenchmarkFormatError("Benchmark must contain a non-empty cases list")
    ids: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise BenchmarkFormatError("Each benchmark case must be an object")
        case_id = str(case.get("case_id") or "")
        query = case.get("query")
        if not case_id or case_id in ids or not isinstance(query, str) or not query.strip():
            raise BenchmarkFormatError("Each case needs a unique ID and a non-empty query")
        ids.add(case_id)
        annotation = case.get("annotation")
        if not isinstance(annotation, dict):
            raise BenchmarkFormatError(f"Case {case_id} is missing its annotation object")
        annotation_status = annotation.get("annotation_status")
        if annotation_status not in {"UNREVIEWED", "EXPERT_REVIEWED"}:
            raise BenchmarkFormatError(f"Case {case_id} has an unsupported annotation status")
        if not isinstance(annotation.get("expert_annotated"), bool):
            raise BenchmarkFormatError(f"Case {case_id} must declare expert_annotated as a boolean")
        if annotation_status == "UNREVIEWED":
            if annotation.get("expert_annotated") is not False:
                raise BenchmarkFormatError(f"Unreviewed case {case_id} must not claim expert annotation")
            if any(annotation.get(name) is not None for name in (
                "expected_workflow", "expected_entities", "relevant_evidence_ids",
                "claim_outcomes", "expected_final_outcome",
            )):
                raise BenchmarkFormatError(f"Unreviewed case {case_id} contains an implicit gold label")
        else:
            if annotation.get("expert_annotated") is not True:
                raise BenchmarkFormatError(f"Reviewed case {case_id} must document expert annotation")
            if annotation.get("expected_workflow") not in {None, "A", "B"}:
                raise BenchmarkFormatError(f"Case {case_id} has an invalid expected workflow")
            for field_name in ("expected_entities", "relevant_evidence_ids"):
                values = annotation.get(field_name)
                if values is not None and (
                    not isinstance(values, list)
                    or any(not isinstance(value, str) or not value.strip() for value in values)
                ):
                    raise BenchmarkFormatError(f"Case {case_id} has invalid {field_name}")
            claim_outcomes = annotation.get("claim_outcomes")
            if claim_outcomes is not None and not isinstance(claim_outcomes, list):
                raise BenchmarkFormatError(f"Case {case_id} claim_outcomes must be a list")
            if isinstance(claim_outcomes, list):
                for claim in claim_outcomes:
                    if (not isinstance(claim, dict)
                            or not isinstance(claim.get("claim_id"), str)
                            or claim.get("outcome") not in _REVIEWED_OUTCOMES
                            or not isinstance(claim.get("evidence_ids", []), list)
                            or any(not isinstance(value, str) for value in claim.get("evidence_ids", []))):
                        raise BenchmarkFormatError(f"Case {case_id} has a malformed reviewed claim outcome")
            expected_outcome = annotation.get("expected_final_outcome")
            if expected_outcome is not None and expected_outcome not in _REVIEWED_OUTCOMES:
                raise BenchmarkFormatError(f"Case {case_id} has an invalid expected final outcome")
            if all(annotation.get(name) is None for name in (
                "expected_workflow", "expected_entities", "relevant_evidence_ids",
                "claim_outcomes", "expected_final_outcome",
            )):
                raise BenchmarkFormatError(f"Reviewed case {case_id} has no gold labels")
        for source in case.get("candidate_sources", []) or []:
            if not isinstance(source, dict) or source.get("candidate_only") is not True:
                raise BenchmarkFormatError(f"Case {case_id} has a source that is not marked candidate-only")
            relevance = source.get("relevance_annotation")
            if relevance is not None:
                if annotation_status != "EXPERT_REVIEWED":
                    raise BenchmarkFormatError(f"Case {case_id} candidate source has an unreviewed relevance label")
                if relevance not in _SOURCE_RELEVANCE_LABELS:
                    raise BenchmarkFormatError(f"Case {case_id} has an invalid source relevance annotation")
    return dataset


def load_benchmark(path: str | Path = DEFAULT_DATASET) -> tuple[dict[str, Any], str]:
    path = Path(path)
    raw_bytes = path.read_bytes()
    dataset = json.loads(raw_bytes.decode("utf-8"))
    validate_benchmark_dataset(dataset, source_name=str(path))
    return dataset, hashlib.sha256(raw_bytes).hexdigest()


def _jsonable(value: Any) -> Any:
    """Convert nested agent results to real JSON data without repr-string fallbacks."""
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return _jsonable(value.model_dump(mode="json"))
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"Cannot serialize benchmark output type {type(value).__name__}")


def load_ablation(path: str | Path, ablation_id: str) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("schema_version") != "cosin.ablation-matrix.v1":
        raise BenchmarkFormatError("Unsupported ablation matrix schema")
    match = next((item for item in config.get("variants", []) if item.get("id") == ablation_id), None)
    if not match:
        raise BenchmarkFormatError(f"Unknown ablation configuration: {ablation_id}")
    if match.get("executable") is not True:
        raise BenchmarkFormatError(
            f"Ablation {ablation_id} is not executable: {match.get('blocking_reason', 'unsupported configuration')}"
        )
    return {**match, "shared_random_seed": config.get("shared_random_seed")}


def select_cases(dataset: dict[str, Any], *, case_id: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
    cases = list(dataset["cases"])
    if case_id:
        cases = [case for case in cases if case["case_id"] == case_id]
        if not cases:
            raise BenchmarkFormatError(f"Case not found: {case_id}")
    if limit is not None:
        if limit < 1:
            raise BenchmarkFormatError("--limit must be positive")
        cases = cases[:limit]
    return cases


def _prediction(run: Any, case: dict[str, Any]) -> dict[str, Any]:
    interpretation = getattr(run, "interpretation", None)
    verification = getattr(run, "verification", None)
    judgment = getattr(run, "judgment", None)
    summary = getattr(interpretation, "structured_summary", {}) or {}
    claims = getattr(interpretation, "claims", []) or []
    return {
        "case_id": case["case_id"],
        "query": case["query"],
        "run_id": run.request_id,
        "audit_path": run.audit_path,
        "workflow": run.workflow,
        "intent_type": run.intent_type,
        "final_status": run.status,
        "scientific_verdict": run.scientific_verdict,
        "administrative_decision": run.administrative_decision,
        "research_plan": (run.router_result or {}).get("research_plan"),
        "evidence_ids": [
            str(item.get("record_id") or item.get("evidence_id") or "")
            for item in (run.source_records or []) if isinstance(item, dict)
        ],
        "agent2_summary": _jsonable(summary),
        "agent2_claims": _jsonable(claims),
        "agent3_verification": _jsonable(verification),
        "agent4_judgment": _jsonable(judgment),
        "rs": run.relevance_score,
        "ds": run.decision_score,
        "stage_timings_ms": _jsonable(run.stage_timings_ms),
        "source_status": _jsonable(run.source_status),
        "experiment_config": _jsonable(run.experiment_config),
    }


def _compute_metrics(cases: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Score only labels explicitly marked expert-reviewed in the dataset."""
    by_id = {prediction["case_id"]: prediction for prediction in predictions}
    reviewed = [
        case for case in cases
        if case.get("annotation", {}).get("annotation_status") == "EXPERT_REVIEWED"
        and case.get("annotation", {}).get("expert_annotated") is True
    ]
    if not reviewed:
        return {
            "status": "NOT_EVALUABLE",
            "reason": "selected cases contain no expert-reviewed annotations",
            "agent0_routing": {"status": "NOT_EVALUABLE"},
            "agent0_entities": {"status": "NOT_EVALUABLE"},
            "retrieval": {"status": "NOT_EVALUABLE"},
            "final_outcome": {"status": "NOT_EVALUABLE"},
            "abstention": {"status": "NOT_EVALUABLE"},
        }

    routing_cases = [case for case in reviewed if case["annotation"].get("expected_workflow") is not None]
    routing = classification_metrics(
        [case["annotation"]["expected_workflow"] for case in routing_cases],
        [str(by_id[case["case_id"]].get("workflow") or "NOT_EVALUABLE") for case in routing_cases],
        labels=["A", "B"],
    ) if routing_cases else {"status": "NOT_EVALUABLE", "reason": "no reviewed workflow labels"}

    entity_gold: list[set[str]] = []
    entity_predicted: list[set[str]] = []
    for case in reviewed:
        expected = case["annotation"].get("expected_entities")
        if expected is None:
            continue
        plan = by_id[case["case_id"]].get("research_plan") or {}
        predicted_entities = plan.get("compounds", []) if isinstance(plan, dict) else []
        entity_gold.append({str(value).strip().casefold() for value in expected if str(value).strip()})
        entity_predicted.append({str(value).strip().casefold() for value in predicted_entities if str(value).strip()})
    if entity_gold:
        tp = sum(len(actual & guess) for actual, guess in zip(entity_gold, entity_predicted))
        fp = sum(len(guess - actual) for actual, guess in zip(entity_gold, entity_predicted))
        fn = sum(len(actual - guess) for actual, guess in zip(entity_gold, entity_predicted))
        entity_metrics: dict[str, Any] = {
            "status": "EVALUABLE",
            "case_count": len(entity_gold),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
        }
    else:
        entity_metrics = {"status": "NOT_EVALUABLE", "reason": "no reviewed entity labels"}

    retrieval_cases = [case for case in reviewed if case["annotation"].get("relevant_evidence_ids") is not None]
    retrieval_per_case = {
        case["case_id"]: retrieval_metrics(
            case["annotation"]["relevant_evidence_ids"],
            by_id[case["case_id"]].get("evidence_ids", []),
        )
        for case in retrieval_cases
    }
    evaluable_retrieval = [
        result for result in retrieval_per_case.values() if result.get("status") == "EVALUABLE"
    ]
    retrieval_summary: dict[str, Any] = {"status": "NOT_EVALUABLE", "per_case": retrieval_per_case}
    if evaluable_retrieval:
        retrieval_summary = {
            "status": "EVALUABLE",
            "case_count": len(evaluable_retrieval),
            "per_case": retrieval_per_case,
            "macro_precision_at_5": sum(float(item["precision_at_k"]) for item in evaluable_retrieval) / len(evaluable_retrieval),
            "macro_recall_at_5": sum(float(item["recall_at_k"]) for item in evaluable_retrieval) / len(evaluable_retrieval),
            "macro_mrr": sum(float(item["mrr"]) for item in evaluable_retrieval) / len(evaluable_retrieval),
            "macro_ndcg_at_5": sum(float(item["ndcg_at_k"]) for item in evaluable_retrieval) / len(evaluable_retrieval),
        }

    outcome_cases = [case for case in reviewed if case["annotation"].get("expected_final_outcome") is not None]
    outcomes = {"status": "NOT_EVALUABLE", "reason": "no reviewed final outcome labels"}
    abstention = {"status": "NOT_EVALUABLE", "reason": "no reviewed final outcome labels"}
    if outcome_cases:
        gold = [case["annotation"]["expected_final_outcome"] for case in outcome_cases]
        predicted: list[str] = []
        for case in outcome_cases:
            prediction = by_id[case["case_id"]]
            decision = prediction.get("scientific_verdict")
            if decision not in _REVIEWED_OUTCOMES:
                decision = prediction.get("administrative_decision")
            if decision not in _REVIEWED_OUTCOMES:
                status = prediction.get("final_status")
                decision = "INSUFFICIENT_EVIDENCE" if status == "NEEDS_MORE_EVIDENCE" else status
            predicted.append(decision if decision in _REVIEWED_OUTCOMES else "NOT_EVALUABLE")
        outcomes = classification_metrics(gold, predicted, labels=sorted(_REVIEWED_OUTCOMES))
        abstention = abstention_metrics(gold, predicted)

    return {
        "status": "EVALUABLE",
        "expert_reviewed_case_count": len(reviewed),
        "agent0_routing": routing,
        "agent0_entities": entity_metrics,
        "retrieval": retrieval_summary,
        "final_outcome": outcomes,
        "abstention": abstention,
        "scope_note": "Metrics cover only available expert labels; absent annotation types remain NOT_EVALUABLE.",
    }


def run_cases(
    dataset: dict[str, Any],
    cases: list[dict[str, Any]],
    ablation: dict[str, Any],
    *,
    output_root: str | Path = PROJECT_ROOT / "data" / "processed" / "evaluations",
) -> Path:
    """Execute selected cases into a newly created, immutable run directory."""
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = root / f"{dataset['dataset_id']}_{ablation['id']}_{stamp}_{uuid.uuid4().hex[:8]}"
    destination.mkdir(exist_ok=False)

    from agents.orchestrator import ResearchOrchestrator

    planner = ScientificResearchPlanner(enabled=bool(ablation["agent0_llm_planning"]))
    orchestrator = ResearchOrchestrator(
        audit_dir=destination / "runs",
        planner=planner,
        enable_agent3=bool(ablation["agent3_independent_verification"]),
        enable_agent4=bool(ablation["agent4_scientific_judge"]),
        enable_counter_evidence=bool(ablation["agent3_counter_evidence"]),
        enable_kg_fallback=bool(ablation["agent1_kg_fallback"]),
        random_seed=ablation.get("shared_random_seed"),
    )
    predictions: list[dict[str, Any]] = []
    for case in cases:
        result = orchestrator.run(case["query"])
        predictions.append(_prediction(result, case))

    metadata = {
        "dataset_id": dataset["dataset_id"],
        "dataset_schema_version": dataset["schema_version"],
        "dataset_status": dataset.get("dataset_status"),
        "ablation": ablation,
        "models": {"agent0": AGENT0_MODEL, "agent2": CHEMLLM_MODEL, "agent4": JUDGE_MODEL},
        "created_at": datetime.now(timezone.utc).isoformat(),
        "case_count": len(cases),
        "metrics_status": "EXPERT_ANNOTATION_METRICS" if any(
            case.get("annotation", {}).get("annotation_status") == "EXPERT_REVIEWED"
            for case in cases
        ) else "NOT_COMPUTED_UNEXPERT_ANNOTATED_DATASET",
        "metrics": _compute_metrics(cases, predictions),
        "results_status": "PREDICTIONS_ONLY_NOT_A_BENCHMARK_RESULT",
        "predictions": predictions,
    }
    (destination / "predictions.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    (destination / "experiment_config.json").write_text(
        json.dumps({"ablation": ablation, "models": metadata["models"]}, indent=2), encoding="utf-8",
    )
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--ablation-matrix", default=str(DEFAULT_ABLATIONS))
    parser.add_argument("--ablation", default="full_cosin")
    parser.add_argument("--case-id")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--execute", action="store_true", help="Run live agents/providers and write a unique results directory")
    parser.add_argument("--output-root", default=str(PROJECT_ROOT / "data" / "processed" / "evaluations"))
    args = parser.parse_args(argv)
    try:
        dataset, checksum = load_benchmark(args.dataset)
        cases = select_cases(dataset, case_id=args.case_id, limit=args.limit)
        ablation = load_ablation(args.ablation_matrix, args.ablation)
        if not args.execute:
            print(json.dumps({
                "mode": "DRY_RUN",
                "dataset_id": dataset["dataset_id"],
                "dataset_sha256": checksum,
                "selected_cases": [case["case_id"] for case in cases],
                "case_count": len(cases),
                "all_labels_expert_reviewed": all(
                    case["annotation"].get("annotation_status") == "EXPERT_REVIEWED"
                    and case["annotation"].get("expert_annotated") is True
                    for case in cases
                ),
                "ablation": ablation,
                "results_written": False,
            }, indent=2))
            return 0
        if not args.case_id and args.limit is None:
            raise BenchmarkFormatError("Live execution requires an explicit --case-id or --limit")
        destination = run_cases(dataset, cases, ablation, output_root=args.output_root)
        print(f"Predictions written to: {destination}")
        print("Metrics status: NOT_COMPUTED_UNEXPERT_ANNOTATED_DATASET")
        return 0
    except (OSError, json.JSONDecodeError, BenchmarkFormatError) as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
