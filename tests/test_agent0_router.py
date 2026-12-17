"""Unit tests for Agent 0 deterministic rule-based intent detection & routing."""

import unittest
from agents.agent0_router import (
    INTENT_AMBIGUOUS,
    INTENT_CHEMICAL_MODIFICATION,
    INTENT_COMPOUND_COMPARISON,
    INTENT_COMPOUND_LOOKUP,
    INTENT_DRUG_COMBINATION,
    INTENT_FORMULATION_CHANGE,
    INTENT_HYPOTHESIS_TEST,
    INTENT_MECHANISM_QUERY,
    INTENT_SAFETY_QUERY,
    INTENT_TOXICITY_LOOKUP,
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
        res = route_query("Ibuprofen reduces prostaglandin synthesis in inflammatory models.")
        self.assertEqual(res.workflow, WORKFLOW_B)
        self.assertEqual(res.compound_name, "ibuprofen")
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

    def test_multi_compound_comparison_retains_all_compounds(self):
        res = route_query(
            "Compare aspirin and triflusal. Does triflusal demonstrate improved anti-inflammatory activity compared with aspirin?"
        )
        self.assertEqual(res.workflow, WORKFLOW_B)
        self.assertEqual(res.intent_type, INTENT_COMPOUND_COMPARISON)
        self.assertTrue(res.comparison_requested)
        self.assertEqual(res.compounds, ["aspirin", "triflusal"])

    def test_drug_combination_and_chemical_modification_extraction(self):
        comb = route_query("If aspirin is combined with ibuprofen, does it reduce antiplatelet effect?")
        self.assertEqual(comb.workflow, WORKFLOW_B)
        self.assertEqual(comb.intent_type, INTENT_DRUG_COMBINATION)
        self.assertEqual(comb.compounds, ["aspirin", "ibuprofen"])

        mod = route_query("Adding fluorine to aspirin improves anti-inflammatory activity.")
        self.assertEqual(mod.workflow, WORKFLOW_B)
        self.assertEqual(mod.intent_type, INTENT_CHEMICAL_MODIFICATION)
        self.assertEqual(mod.parent_compound, "aspirin")
        self.assertEqual(mod.proposed_modification, "fluorination")

    def test_general_fluorination_hypothesis_does_not_create_a_fake_compound(self):
        res = route_query(
            "Introducing fluorine into a molecule can improve metabolic stability, binding affinity or pharmacokinetic properties."
        )
        self.assertEqual(res.workflow, WORKFLOW_B)
        self.assertEqual(res.intent_type, INTENT_CHEMICAL_MODIFICATION)
        self.assertEqual(res.compound_name, "")
        self.assertEqual(res.compounds, [])
        self.assertEqual(res.proposed_modification, "fluorination")
        self.assertEqual(res.modification_position, "unspecified")
        self.assertEqual(res.structure_resolution_status, "unresolved_underspecified")
        self.assertEqual(
            res.proposed_effects,
            ["metabolic stability", "binding affinity", "pharmacokinetic properties"],
        )

    def test_named_compound_modification_does_not_invent_a_position(self):
        res = route_query("Introducing fluorine into aspirin may improve metabolic stability.")
        self.assertEqual(res.workflow, WORKFLOW_B)
        self.assertEqual(res.compound_name, "aspirin")
        self.assertEqual(res.parent_compound, "aspirin")
        self.assertEqual(res.proposed_modification, "fluorination")
        self.assertEqual(res.modification_position, "unspecified")
        self.assertEqual(res.structure_resolution_status, "unresolved_underspecified")

    def test_toxicity_lookup_routes_to_workflow_a(self):
        res = route_query("What is the toxicity information available for aspirin?")
        self.assertEqual(res.workflow, WORKFLOW_A)
        self.assertEqual(res.intent_type, INTENT_TOXICITY_LOOKUP)
        self.assertEqual(res.compound_name, "aspirin")


if __name__ == "__main__":
    unittest.main()
