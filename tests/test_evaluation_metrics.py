import unittest

from agents.evaluation_metrics import (
    abstention_metrics,
    classification_metrics,
    false_administrative_approval_metrics,
    operational_outcome_metrics,
    retrieval_metrics,
    wilson_interval,
)


class EvaluationMetricTests(unittest.TestCase):
    def test_unannotated_retrieval_is_not_scored_as_a_miss(self):
        result = retrieval_metrics(None, ["pmid:1"], k=5)
        self.assertEqual(result["status"], "NOT_EVALUABLE")
        self.assertNotIn("recall_at_k", result)

    def test_retrieval_metrics_use_gold_ids_and_standard_rank_discount(self):
        result = retrieval_metrics(["a", "c"], ["b", "a", "c"], k=3)
        self.assertEqual(result["status"], "EVALUABLE")
        self.assertAlmostEqual(result["precision_at_k"], 2 / 3)
        self.assertEqual(result["recall_at_k"], 1.0)
        self.assertEqual(result["mrr"], 0.5)
        self.assertAlmostEqual(result["ndcg_at_k"], 0.6934264036172708)
        self.assertIsNotNone(result["recall_at_k_wilson_95"])

    def test_classification_reports_per_class_and_rejects_unknown_labels(self):
        result = classification_metrics(
            ["SUPPORTED", "ABSTAIN", "ABSTAIN"],
            ["SUPPORTED", "ABSTAIN", "CONTRADICTED"],
            labels=["SUPPORTED", "ABSTAIN", "CONTRADICTED"],
        )
        self.assertEqual(result["accuracy"], 2 / 3)
        self.assertIn("ABSTAIN", result["per_class"])
        with self.assertRaises(ValueError):
            classification_metrics(["OTHER"], ["SUPPORTED"], labels=["SUPPORTED"])

    def test_false_approval_and_abstention_metrics(self):
        result = abstention_metrics(
            ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"],
            ["SUPPORTED", "SUPPORTED", "ABSTAIN"],
        )
        self.assertEqual(result["false_approval_rate"], 0.5)
        self.assertEqual(result["abstention_accuracy"], 1.0)

    def test_false_administrative_approval_has_an_explicit_nonapproval_denominator(self):
        result = false_administrative_approval_metrics(
            ["APPROVED", "NEEDS_MORE_EVIDENCE", "ABSTAIN", "NOT_EVALUABLE"],
            ["APPROVED", "APPROVED_WITH_LIMITATIONS", "ABSTAIN", "APPROVED"],
        )
        self.assertEqual(result["false_administrative_approvals"], 1)
        self.assertEqual(result["gold_non_approved_administrative_cases"], 2)
        self.assertEqual(result["false_administrative_approval_rate"], 0.5)

    def test_operational_rates_use_all_attempts_and_labeled_abstention_cases(self):
        result = operational_outcome_metrics(
            expected_abstention=[True, False], predicted_abstention=[True, True],
            answered=[True, False, True], technical_failure=[False, True, False],
        )
        self.assertEqual(result["appropriate_abstention_recall"]["denominator"], 1)
        self.assertEqual(result["over_abstention_rate"]["denominator"], 1)
        self.assertEqual(result["answer_coverage"]["denominator"], 3)
        self.assertEqual(result["technical_failure_rate"]["denominator"], 3)

    def test_wilson_interval_handles_zero_trials(self):
        self.assertIsNone(wilson_interval(0, 0))
        lo, hi = wilson_interval(5, 10)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)


if __name__ == "__main__":
    unittest.main()
