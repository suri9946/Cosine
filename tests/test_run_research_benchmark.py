import contextlib
import copy
import io
import unittest
from dataclasses import dataclass
from unittest.mock import patch

from agents.run_research_benchmark import (
    BenchmarkFormatError,
    DEFAULT_ABLATIONS,
    DEFAULT_DATASET,
    load_ablation,
    load_benchmark,
    main,
    _reproducibility_metadata,
    _compute_metrics,
    _jsonable,
    select_cases,
    validate_benchmark_dataset,
)


class ResearchBenchmarkRunnerTests(unittest.TestCase):
    def test_versioned_dataset_is_unreviewed_and_candidate_sources_are_not_gold(self):
        dataset, checksum = load_benchmark(DEFAULT_DATASET)
        self.assertEqual(dataset["dataset_status"], "UNREVIEWED_SCAFFOLD")
        self.assertEqual(len(checksum), 64)
        for case in dataset["cases"]:
            self.assertIsNone(case["annotation"]["expected_final_outcome"])
            self.assertFalse(case["annotation"]["expert_annotated"])
            for source in case["candidate_sources"]:
                self.assertTrue(source["candidate_only"])
                self.assertIsNone(source["relevance_annotation"])

    def test_ablation_manifest_only_allows_implemented_variants(self):
        full = load_ablation(DEFAULT_ABLATIONS, "full_cosin")
        self.assertTrue(full["agent3_independent_verification"])
        self.assertTrue(full["agent4_scientific_judge"])
        with self.assertRaises(BenchmarkFormatError):
            load_ablation(DEFAULT_ABLATIONS, "without_hybrid_retrieval")

    def test_case_selection_and_default_dry_run_do_not_write_results(self):
        dataset, _ = load_benchmark(DEFAULT_DATASET)
        self.assertEqual([item["case_id"] for item in select_cases(dataset, limit=1)], ["Q001"])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["--case-id", "Q006"])
        self.assertEqual(code, 0)
        self.assertIn('"mode": "DRY_RUN"', out.getvalue())
        self.assertIn('"results_written": false', out.getvalue())

    def test_unreviewed_cases_still_report_observed_coverage_and_failures(self):
        dataset, _ = load_benchmark(DEFAULT_DATASET)
        cases = dataset["cases"][:2]
        metrics = _compute_metrics(cases, [
            {"case_id": cases[0]["case_id"], "answer_present": True, "technical_execution_failure": False},
            {"case_id": cases[1]["case_id"], "answer_present": False, "technical_execution_failure": True},
        ])
        self.assertEqual(metrics["answer_coverage"]["value"], 0.5)
        self.assertEqual(metrics["technical_failure_rate"]["value"], 0.5)
        self.assertEqual(metrics["appropriate_abstention_recall"]["status"], "NOT_EVALUABLE")

    def test_live_execution_requires_explicit_scope(self):
        out = io.StringIO()
        with contextlib.redirect_stderr(out):
            code = main(["--execute"])
        self.assertEqual(code, 2)
        self.assertIn("explicit --case-id or --limit", out.getvalue())

    def test_unreviewed_dataset_cannot_smuggle_source_relevance_labels(self):
        dataset, _ = load_benchmark(DEFAULT_DATASET)
        altered = copy.deepcopy(dataset)
        altered["cases"][0]["candidate_sources"] = [{
            "source_key": "pmid:1", "candidate_only": True,
            "relevance_annotation": "RELEVANT",
        }]
        with self.assertRaisesRegex(BenchmarkFormatError, "unreviewed relevance"):
            validate_benchmark_dataset(altered)

    def test_expert_reviewed_labels_are_validated_and_scored(self):
        dataset, _ = load_benchmark(DEFAULT_DATASET)
        altered = copy.deepcopy(dataset)
        case = altered["cases"][0]
        case["annotation"] = {
            "annotation_status": "EXPERT_REVIEWED",
            "expert_annotated": True,
            "expected_workflow": "B",
            "expected_entities": ["aspirin"],
            "relevant_evidence_ids": ["pmid:1"],
            "claim_outcomes": None,
            "expected_final_outcome": "SUPPORTED",
        }
        loaded = validate_benchmark_dataset(altered)
        metrics = _compute_metrics(loaded["cases"][:1], [{
            "case_id": "Q001", "workflow": "B", "research_query": {"requested_compounds": ["aspirin"]},
            "evidence_ids": ["pmid:1"], "scientific_verdict": "SUPPORTED",
        }])
        self.assertEqual(metrics["agent0_routing"]["accuracy"], 1.0)
        self.assertEqual(metrics["agent0_entities"]["recall"], 1.0)
        self.assertEqual(metrics["retrieval"]["macro_recall_at_5"], 1.0)
        self.assertEqual(metrics["final_outcome"]["accuracy"], 1.0)

    def test_scientific_verdict_does_not_fall_back_to_administrative_decision(self):
        dataset, _ = load_benchmark(DEFAULT_DATASET)
        case = copy.deepcopy(dataset["cases"][0])
        case["annotation"] = {
            "annotation_status": "EXPERT_REVIEWED", "expert_annotated": True,
            "expected_scientific_verdict": "SUPPORTED",
            "expected_administrative_decision": "NEEDS_MORE_EVIDENCE",
            "expected_final_execution_status": "NEEDS_MORE_EVIDENCE",
            "expected_answer_approved": False,
            "expected_abstention_appropriate": True,
        }
        prediction = {
            "case_id": case["case_id"], "scientific_verdict": "SUPPORTED",
            "administrative_decision": "NEEDS_MORE_EVIDENCE",
            "final_execution_status": "NEEDS_MORE_EVIDENCE",
            "actual_answer_approved": False, "abstained": True,
            "technical_execution_failure": False, "answer_present": True,
        }
        metrics = _compute_metrics([case], [prediction])
        self.assertEqual(metrics["scientific_verdict_classification"]["accuracy"], 1.0)
        self.assertEqual(metrics["administrative_decision_classification"]["classification"]["accuracy"], 1.0)
        self.assertEqual(metrics["administrative_decision_classification"]["false_administrative_approval_rate"], 0.0)
        self.assertEqual(metrics["answer_approval_classification"]["accuracy"], 1.0)
        self.assertEqual(metrics["appropriate_abstention_recall"]["value"], 1.0)

    def test_unavailable_verification_and_missing_label_families_are_separate(self):
        dataset, _ = load_benchmark(DEFAULT_DATASET)
        case = copy.deepcopy(dataset["cases"][0])
        case["annotation"] = {
            "annotation_status": "EXPERT_REVIEWED", "expert_annotated": True,
            "expected_scientific_verdict": "VERIFICATION_UNAVAILABLE",
            "expected_administrative_decision": "ABSTAIN",
            "expected_abstention_appropriate": True,
        }
        prediction = {
            "case_id": case["case_id"], "scientific_verdict": "VERIFICATION_UNAVAILABLE",
            "administrative_decision": "ABSTAIN", "final_execution_status": "ABSTAIN",
            "actual_answer_approved": False, "abstained": True,
            "technical_execution_failure": True, "answer_present": False,
        }
        metrics = _compute_metrics([case], [prediction])
        self.assertEqual(metrics["scientific_verdict_classification"]["accuracy"], 1.0)
        self.assertEqual(metrics["administrative_decision_classification"]["classification"]["status"], "EVALUABLE")
        self.assertEqual(metrics["answer_approval_classification"]["status"], "NOT_EVALUABLE")
        self.assertEqual(metrics["appropriate_abstention_recall"]["value"], 1.0)
        self.assertEqual(metrics["technical_failure_rate"]["value"], 1.0)

    def test_missing_scientific_gold_label_does_not_use_administrative_label(self):
        dataset, _ = load_benchmark(DEFAULT_DATASET)
        case = copy.deepcopy(dataset["cases"][0])
        case["annotation"] = {
            "annotation_status": "EXPERT_REVIEWED", "expert_annotated": True,
            "expected_administrative_decision": "NEEDS_MORE_EVIDENCE",
        }
        metrics = _compute_metrics([case], [{
            "case_id": case["case_id"], "scientific_verdict": "SUPPORTED",
            "administrative_decision": "NEEDS_MORE_EVIDENCE",
            "final_execution_status": "NEEDS_MORE_EVIDENCE",
            "actual_answer_approved": False, "abstained": True,
            "technical_execution_failure": False, "answer_present": True,
        }])
        self.assertEqual(metrics["scientific_verdict_classification"]["status"], "NOT_EVALUABLE")
        self.assertEqual(metrics["administrative_decision_classification"]["classification"]["accuracy"], 1.0)

    def test_ablation_equivalent_alias_is_not_executable(self):
        with self.assertRaisesRegex(BenchmarkFormatError, "Equivalent to full_cosin"):
            load_ablation(DEFAULT_ABLATIONS, "existing_cosin_architecture")

    def test_reproducibility_metadata_records_source_and_available_model_digest(self):
        with patch("agents.ollama_client.OllamaClient.list_models", return_value=[
            {"name": "llama3.2:3b", "digest": "sha256:judge"},
        ]):
            metadata = _reproducibility_metadata("dataset-hash", {"id": "full_cosin", "shared_random_seed": 17})
        self.assertTrue(metadata["git_commit"])
        self.assertEqual(len(metadata["source_snapshot_sha256"]), 64)
        self.assertEqual(metadata["models"]["agent4"]["digest"], "sha256:judge")
        self.assertEqual(metadata["random_seeds"]["benchmark"], 17)

    def test_nested_agent_results_are_serialized_as_json_objects(self):
        @dataclass
        class Finding:
            status: str
            evidence_ids: list[str]

        result = _jsonable({"verification": Finding("COMPLETED", ["run:agent3:1"])})
        self.assertEqual(result, {"verification": {"status": "COMPLETED", "evidence_ids": ["run:agent3:1"]}})


if __name__ == "__main__":
    unittest.main()
