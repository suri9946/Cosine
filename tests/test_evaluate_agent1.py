import json
import tempfile
import unittest
from pathlib import Path

from agents.evaluate_agent1 import BENCHMARK, SNAPSHOT_SCHEMA, evaluate


class Agent1EvaluatorTests(unittest.TestCase):
    def test_frozen_snapshot_runs_offline_without_constructing_retriever(self):
        benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
        snapshot = {
            "schema_version": SNAPSHOT_SCHEMA,
            "benchmark_id": benchmark["benchmark_id"],
            "cases": [{"case_id": case["id"], "assessment_status": "INSUFFICIENT_EVIDENCE",
                       "direct_candidate_count": (0 if case["id"] == "ABSENT-01" else None), "results": []}
                      for case in benchmark["cases"]],
        }
        with tempfile.NamedTemporaryFile(dir=Path(__file__).parent, suffix=".json", delete=False) as handle:
            path = Path(handle.name)
        try:
            path.write_text(json.dumps(snapshot), encoding="utf-8")
            report = evaluate(snapshot_path=path)
        finally:
            path.unlink(missing_ok=True)
        self.assertEqual(report["evaluation_mode"], "FROZEN_SNAPSHOT")
        self.assertEqual(report["metrics"]["present_case_relevance_at_5"], 0.0)
        self.assertEqual(report["metrics"]["present_case_relevance_denominator"], 8)
        self.assertEqual(report["metrics"]["absent_cases_marked_insufficient"], 1.0)
        self.assertIsNone(report["metrics"]["absent_cases_with_direct_candidates"])
        self.assertEqual(report["metrics"]["absent_cases_with_direct_candidates_known_denominator"], 1)
        self.assertFalse(report["scientific_accuracy_assessed"])

    def test_snapshot_requires_exact_case_ids(self):
        benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
        snapshot = {"schema_version": SNAPSHOT_SCHEMA, "benchmark_id": benchmark["benchmark_id"], "cases": []}
        with tempfile.NamedTemporaryFile(dir=Path(__file__).parent, suffix=".json", delete=False) as handle:
            path = Path(handle.name)
        try:
            path.write_text(json.dumps(snapshot), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly the benchmark case IDs"):
                evaluate(snapshot_path=path)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
