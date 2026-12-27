"""Phase 1 reliability regressions.

These lock the three defects the 2026-12-27 three-system benchmark exposed:
  * a multi-property identity question was routed to the full pipeline and answered nothing, although the
    PubChem record held the answer;
  * one hung model request ran for 33 minutes because the budget is only checked between calls;
  * the deterministic fallback was then skipped as "exhausted", so the run ended with zero evidence.
"""
import unittest
from unittest.mock import Mock

from agents.agent0_router import route_query
from agents.agent1_coverage import QueryContext
from agents.agent1_research_agent import ToolUsingResearchAgent
from agents.agent1_tools import ToolBudgets, ToolRuntime
from agents.orchestrator import _format_workflow_a_answer

COMPOUND = {
    "found": True, "cid": 4091, "molecular_formula": "C4H11N5", "molecular_weight": 129.16,
    "canonical_smiles": "CN(C)C(=N)N=C(N)N", "inchikey": "XZWYZXLIPXDOLR-UHFFFAOYSA-N",
    "iupac_name": "3-(diaminomethylidene)-1,1-dimethylguanidine",
}


class PropertyLookupsReachWorkflowA(unittest.TestCase):
    """A property question must not need the five-agent pipeline to be answered."""

    def test_multiple_properties_still_route_to_workflow_a(self):
        for question in (
            "What is the molecular formula and molecular weight of metformin?",
            "What is the molecular formula, molecular weight and SMILES of aspirin?",
            "What is the molecular weight of atorvastatin?",
            "What is the SMILES and InChIKey of ibuprofen?",
        ):
            with self.subTest(question=question):
                result = route_query(question)
                self.assertEqual(result.workflow, "A", question)
                self.assertEqual(result.intent_type, "COMPOUND_LOOKUP")

    def test_investigation_questions_are_not_captured(self):
        for question in (
            "Does low-dose aspirin reduce the risk of recurrent cardiovascular events after a myocardial infarction?",
            "Adding a fluorine group to aspirin improves anti-inflammatory activity.",
            "Is ibuprofen more effective than paracetamol for acute postoperative dental pain?",
            "Does combining warfarin with aspirin increase the risk of major bleeding?",
        ):
            with self.subTest(question=question):
                self.assertEqual(route_query(question).workflow, "B", question)


class WorkflowAAnswersEveryRequestedProperty(unittest.TestCase):
    def test_formula_and_weight_are_both_reported(self):
        answer = _format_workflow_a_answer(
            "metformin", COMPOUND, {}, "What is the molecular formula and molecular weight of metformin?")
        self.assertIn("C4H11N5", answer)
        self.assertIn("129.16", answer)
        self.assertIn("g/mol", answer)
        self.assertIn("4091", answer)

    def test_only_the_requested_properties_are_reported(self):
        answer = _format_workflow_a_answer("metformin", COMPOUND, {}, "What is the SMILES of metformin?")
        self.assertIn("CN(C)C(=N)N=C(N)N", answer)
        self.assertNotIn("129.16", answer)

    def test_unqualified_compound_question_keeps_the_full_summary(self):
        answer = _format_workflow_a_answer("metformin", COMPOUND, {}, "What is metformin?")
        self.assertIn("C4H11N5", answer)
        self.assertIn("IUPAC Name", answer)

    def test_missing_value_is_reported_rather_than_invented(self):
        answer = _format_workflow_a_answer("ExampleDrug", {"found": False}, {},
                                           "What is the molecular formula of ExampleDrug?")
        self.assertIn("unavailable", answer)
        self.assertNotIn("C4H11N5", answer)


class FallbackReserveIsGuaranteed(unittest.TestCase):
    """The model loop may waste its share; it may not starve the deterministic searches."""

    def _runtime(self, budgets, now):
        return ToolRuntime(run_id="r1", ctx=QueryContext(question="q", compounds=("aspirin",)),
                           connectors=Mock(), enable_kg=False, budgets=budgets, clock=lambda: now[0])

    def test_model_loop_cannot_spend_the_reserve(self):
        now = [0.0]
        budgets = ToolBudgets(max_total_seconds=420.0, fallback_reserve_seconds=90.0)
        runtime = self._runtime(budgets, now)
        self.assertEqual(runtime.deadline_seconds(), 330.0)
        now[0] = 331.0
        self.assertEqual(runtime.time_remaining(), 0.0)
        self.assertTrue(runtime.hard_exhausted())

    def test_releasing_the_reserve_restores_time_for_the_fallback(self):
        now = [0.0]
        runtime = self._runtime(ToolBudgets(max_total_seconds=420.0, fallback_reserve_seconds=90.0), now)
        now[0] = 331.0
        runtime.release_fallback_reserve()
        self.assertFalse(runtime.hard_exhausted())
        self.assertGreaterEqual(runtime.time_remaining(), 80.0)

    def test_reserve_is_guaranteed_even_when_the_model_overran_the_whole_budget(self):
        now = [0.0]
        runtime = self._runtime(ToolBudgets(max_total_seconds=420.0, fallback_reserve_seconds=90.0), now)
        now[0] = 1973.0  # the 33-minute run observed in the benchmark
        runtime.release_fallback_reserve()
        self.assertFalse(runtime.hard_exhausted(),
                         "deterministic searches must still run after a model overrun")
        self.assertGreaterEqual(runtime.time_remaining(), 80.0)

    def test_release_is_idempotent(self):
        now = [0.0]
        runtime = self._runtime(ToolBudgets(max_total_seconds=420.0, fallback_reserve_seconds=90.0), now)
        now[0] = 400.0
        runtime.release_fallback_reserve()
        first = runtime.deadline_seconds()
        now[0] = 460.0
        runtime.release_fallback_reserve()
        self.assertEqual(runtime.deadline_seconds(), first)


class ModelRequestsAreBoundedByTheirBudget(unittest.TestCase):
    def test_read_timeout_shrinks_as_the_budget_is_spent(self):
        now = [0.0]
        budgets = ToolBudgets(max_total_seconds=420.0, model_time_fraction=0.5, fallback_reserve_seconds=90.0)
        agent = ToolUsingResearchAgent(llm=Mock(), literature_agent=Mock(), connectors=Mock(),
                                       budgets=budgets, enable_kg=False, clock=lambda: now[0])
        runtime = ToolRuntime(run_id="r1", ctx=QueryContext(question="q", compounds=("aspirin",)),
                              connectors=Mock(), enable_kg=False, budgets=budgets, clock=lambda: now[0])
        self.assertAlmostEqual(agent._model_read_timeout(runtime), 210.0, places=1)
        now[0] = 200.0
        self.assertAlmostEqual(agent._model_read_timeout(runtime), 10.0, places=1)
        now[0] = 1000.0
        self.assertEqual(agent._model_read_timeout(runtime), 5.0)  # never zero or negative


if __name__ == "__main__":
    unittest.main()
