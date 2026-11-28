"""Intent detection and routing tests (upgraded from legacy topic detection)."""

import unittest
from agents.agent0_router import (
    INTENT_COMPOUND_LOOKUP,
    INTENT_SAFETY_QUERY,
    WORKFLOW_A,
    WORKFLOW_B,
    route_query,
)


class QuestionTopicDetectionTests(unittest.TestCase):
    def test_plain_structure_question_routes_to_workflow_a(self):
        res = route_query("What is the molecular formula and structure of paracetamol?")
        self.assertEqual(res.workflow, WORKFLOW_A)
        self.assertEqual(res.compound_name, "paracetamol")
        self.assertEqual(res.intent_type, INTENT_COMPOUND_LOOKUP)

    def test_long_term_harm_question_routes_to_safety_workflow_b(self):
        res = route_query("can taking paracetamol cause liver toxicity in overdose")
        self.assertEqual(res.workflow, WORKFLOW_B)
        self.assertEqual(res.compound_name, "paracetamol")
        self.assertEqual(res.intent_type, INTENT_SAFETY_QUERY)


if __name__ == "__main__":
    unittest.main()
