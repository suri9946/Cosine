"""Unit tests for Agent 0 deterministic rule-based intent detection & routing."""

import unittest
from agents.agent0_router import (
    INTENT_AMBIGUOUS,
    INTENT_COMPOUND_LOOKUP,
    INTENT_FORMULATION_CHANGE,
    INTENT_HYPOTHESIS_TEST,
    INTENT_MECHANISM_QUERY,
    INTENT_SAFETY_QUERY,
    WORKFLOW_A,
    WORKFLOW_B,
    route_query,
)


class Agent0RouterTests(unittest.TestCase):
    def test_simple_compound_lookup_routes_to_workflow_a(self):
        res = route_query("What is aspirin?")
        self.assertEqual(res.workflow, WORKFLOW_A)
        self.assertEqual(res.compound_name, "aspirin")
        self.assertEqual(res.intent_type, INTENT_COMPOUND_LOOKUP)
        self.assertFalse(res.is_ambiguous)

    def test_formula_and_structure_lookup_routes_to_workflow_a(self):
        for q in (
            "What is the molecular formula of ibuprofen?",
            "What does paracetamol look like?",
            "Show the 2D structure of metformin",
        ):
            res = route_query(q)
            self.assertEqual(res.workflow, WORKFLOW_A, q)
            self.assertFalse(res.is_ambiguous, q)

    def test_hypothesis_routes_to_workflow_b(self):
        res = route_query("Adding a fluorine group to aspirin improves anti-inflammatory activity.")
        self.assertEqual(res.workflow, WORKFLOW_B)
        self.assertEqual(res.compound_name, "aspirin")
        self.assertEqual(res.intent_type, INTENT_HYPOTHESIS_TEST)

    def test_formulation_query_routes_to_workflow_b(self):
        res = route_query("Does switching tablet binder excipient in ibuprofen improve dissolution?")
        self.assertEqual(res.workflow, WORKFLOW_B)
        self.assertEqual(res.compound_name, "ibuprofen")
        self.assertEqual(res.intent_type, INTENT_FORMULATION_CHANGE)

    def test_mechanism_and_safety_route_to_workflow_b(self):
        mech = route_query("What is the mechanism of action of metformin?")
        self.assertEqual(mech.workflow, WORKFLOW_B)
        self.assertEqual(mech.intent_type, INTENT_MECHANISM_QUERY)

        safety = route_query("How does paracetamol cause liver toxicity in overdose?")
        self.assertEqual(safety.workflow, WORKFLOW_B)
        self.assertEqual(safety.intent_type, INTENT_SAFETY_QUERY)

    def test_ambiguous_or_empty_query_routes_conservatively_to_workflow_b(self):
        empty = route_query("")
        self.assertEqual(empty.workflow, WORKFLOW_B)
        self.assertTrue(empty.is_ambiguous)
        self.assertEqual(empty.intent_type, INTENT_AMBIGUOUS)

        unclear = route_query("Tell me something interesting about clinical outcomes.")
        self.assertEqual(unclear.workflow, WORKFLOW_B)
        self.assertTrue(unclear.is_ambiguous)


if __name__ == "__main__":
    unittest.main()
