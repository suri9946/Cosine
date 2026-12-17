"""Agent 0: deterministic scientific query understanding (no model, no network)."""

import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from agents.agent0_router import (
    INTENT_CHEMICAL_MODIFICATION,
    INTENT_COMPOUND_COMPARISON,
    INTENT_DRUG_COMBINATION,
    ResearchQuery,
    WORKFLOW_A,
    WORKFLOW_B,
    extract_all_compounds,
    route_query,
)

ASPIRIN_QUERY = "Adding a fluorine group to aspirin improves anti-inflammatory activity."
ROOT = Path(__file__).resolve().parents[1]


def rq(query):
    return route_query(query).research_query


class RequiredAcceptanceExtraction(unittest.TestCase):
    def test_aspirin_fluorine_query_is_fully_understood(self):
        result = route_query(ASPIRIN_QUERY)
        q = result.research_query
        self.assertEqual(result.workflow, WORKFLOW_B)
        self.assertEqual(result.intent_type, INTENT_CHEMICAL_MODIFICATION)
        self.assertEqual(q["parent_compound"], "aspirin")
        self.assertEqual(q["requested_compounds"], ["aspirin"])
        self.assertEqual(q["modification"]["name"], "fluorination")
        self.assertEqual(q["modification"]["group"], "fluorine")
        self.assertEqual(q["modification"]["operation"], "addition")
        self.assertEqual(q["modification"]["position"], "unspecified")
        self.assertEqual(q["pharmacological_endpoint"], "anti-inflammatory activity")
        self.assertEqual(q["hypothesis"]["direction"], "improve")
        self.assertFalse(q["hypothesis"]["negated"])
        self.assertIn("modification_position", q["missing_information"])
        self.assertEqual(q["research_purpose"], "modification_hypothesis_verification")

    def test_proposed_modification_is_not_a_verified_compound(self):
        q = rq(ASPIRIN_QUERY)
        self.assertEqual(q["modification"]["status"], "PROPOSED_UNVERIFIED")
        self.assertEqual(q["modification"]["derivative_identity"], "UNRESOLVED")
        self.assertEqual(q["requested_compounds"], ["aspirin"])  # no fluoro-aspirin compound invented
        self.assertEqual(route_query(ASPIRIN_QUERY).structure_resolution_status, "unresolved_underspecified")

    def test_every_extracted_entity_has_a_supporting_span_in_the_query(self):
        q = rq(ASPIRIN_QUERY)
        by_field = {}
        for span in q["spans"]:
            self.assertEqual(ASPIRIN_QUERY[span["start"]:span["end"]].casefold(), span["text"].casefold())
            by_field.setdefault(span["field"], []).append(span["text"])
        for needed in ("compound", "modification", "endpoint", "hypothesis_direction"):
            self.assertIn(needed, by_field)
        self.assertEqual(by_field["compound"], ["aspirin"])

    def test_evidence_requirements_for_agent1(self):
        req = rq(ASPIRIN_QUERY)["evidence_requirements"]
        self.assertTrue(req["needs_direct_modification_evidence"])
        self.assertEqual(req["needs_endpoint_evidence"], ["anti-inflammatory activity"])
        self.assertTrue(req["needs_contradictory_search"])
        self.assertIn("modification", req["categories"])
        self.assertIn("contradictory", req["categories"])
        self.assertFalse(req["needs_excipient_information"])


class ValidationOfTheQueryObject(unittest.TestCase):
    def test_tampered_span_is_rejected(self):
        data = rq(ASPIRIN_QUERY)
        data["spans"][0]["text"] = "ibuprofen"
        with self.assertRaises(ValidationError):
            ResearchQuery.model_validate(data)

    def test_compound_not_in_query_is_rejected(self):
        data = rq(ASPIRIN_QUERY)
        data["requested_compounds"].append("ibuprofen")
        with self.assertRaises(ValidationError):
            ResearchQuery.model_validate(data)

    def test_parent_must_be_a_requested_compound(self):
        data = rq(ASPIRIN_QUERY)
        data["parent_compound"] = "naproxen"
        with self.assertRaises(ValidationError):
            ResearchQuery.model_validate(data)

    def test_unknown_fields_and_versions_are_rejected(self):
        data = rq(ASPIRIN_QUERY)
        with self.assertRaises(ValidationError):
            ResearchQuery.model_validate({**data, "surprise": 1})
        with self.assertRaises(ValidationError):
            ResearchQuery.model_validate({**data, "schema_version": "cosin.research-query.v0"})

    def test_roundtrip_validates(self):
        for query in (ASPIRIN_QUERY, "What is aspirin?", "Compare aspirin and triflusal", ""):
            ResearchQuery.model_validate(rq(query))


class Paraphrasing(unittest.TestCase):
    PARAPHRASES = (
        "Adding a fluorine group to aspirin improves anti-inflammatory activity.",
        "Introducing fluorine into aspirin enhances its anti-inflammatory activity.",
        "Does attaching a fluorine atom to aspirin improve anti-inflammatory activity?",
        "Fluorinated aspirin shows improved anti-inflammatory activity.",
        "Aspirin fluorination improves anti-inflammatory activity.",
        "The fluorination of aspirin enhances anti-inflammatory activity.",
        "Incorporating a fluorine substituent into aspirin could improve its anti-inflammatory activity.",
    )

    def test_paraphrases_agree_on_parent_modification_endpoint_direction(self):
        for text in self.PARAPHRASES:
            with self.subTest(text):
                q = rq(text)
                self.assertEqual(q["parent_compound"], "aspirin")
                self.assertEqual(q["modification"]["name"], "fluorination")
                self.assertEqual(q["modification"]["position"], "unspecified")
                self.assertEqual(q["pharmacological_endpoint"], "anti-inflammatory activity")
                self.assertEqual(q["hypothesis"]["direction"], "improve")
                self.assertEqual(route_query(text).workflow, WORKFLOW_B)

    def test_direction_vocabulary(self):
        self.assertEqual(rq("Ibuprofen reduces prostaglandin synthesis.")["hypothesis"]["direction"], "decrease")
        self.assertEqual(rq("Naproxen increases platelet aggregation.")["hypothesis"]["direction"], "increase")
        self.assertEqual(rq("Aspirin worsens gastric toxicity.")["hypothesis"]["direction"], "worsen")

    def test_question_vs_claim(self):
        self.assertTrue(rq("Does aspirin reduce inflammation?")["hypothesis"]["is_question"])
        self.assertFalse(rq("Aspirin reduces inflammation.")["hypothesis"]["is_question"])


class Synonyms(unittest.TestCase):
    def test_synonym_resolves_through_verified_table_and_keeps_user_wording(self):
        q = rq("Fluorination of acetylsalicylic acid improves anti-inflammatory activity.")
        self.assertEqual(q["requested_compounds"], ["acetylsalicylic acid"])
        self.assertEqual(q["canonical_compounds"], {"acetylsalicylic acid": "aspirin"})
        self.assertIn("aspirin", q["verified_synonyms"]["acetylsalicylic acid"])
        self.assertEqual(q["parent_compound"], "acetylsalicylic acid")
        entity = q["entities"][0]
        self.assertEqual((entity["relation"], entity["verified"]), ("synonym", True))

    def test_brand_names_map_to_generic(self):
        q = rq("Does Tylenol cause liver toxicity in overdose?")
        self.assertEqual(q["requested_compounds"], ["tylenol"])
        self.assertEqual(q["canonical_compounds"]["tylenol"], "paracetamol")

    def test_two_names_for_one_drug_are_one_compound(self):
        q = rq("Does paracetamol (acetaminophen) cause hepatotoxicity in overdose?")
        self.assertEqual(len(q["requested_compounds"]), 1)

    def test_case_is_normalised_but_span_preserves_original_text(self):
        result = route_query("ASPIRIN reduces inflammation.")
        self.assertEqual(result.compounds, ["aspirin"])
        entity = result.research_query["entities"][0]
        self.assertEqual("ASPIRIN reduces inflammation."[entity["start"]:entity["end"]], "ASPIRIN")


class MultipleCompounds(unittest.TestCase):
    def test_comparison_keeps_both_and_names_comparator(self):
        result = route_query("Does triflusal show improved anti-inflammatory activity compared with aspirin?")
        self.assertEqual(result.compounds, ["triflusal", "aspirin"])
        self.assertEqual(result.research_query["comparator_compounds"], ["aspirin"])

    def test_comparison_intent(self):
        result = route_query("Compare aspirin and triflusal for anti-inflammatory activity.")
        self.assertEqual(result.intent_type, INTENT_COMPOUND_COMPARISON)
        self.assertEqual(result.compounds, ["aspirin", "triflusal"])

    def test_combination_components(self):
        result = route_query("If aspirin is combined with ibuprofen, does it reduce antiplatelet effect?")
        self.assertEqual(result.intent_type, INTENT_DRUG_COMBINATION)
        self.assertEqual(result.research_query["combination_components"], ["aspirin", "ibuprofen"])
        self.assertTrue(result.research_query["evidence_requirements"]["needs_combination_evidence"])

    def test_single_compound_has_no_comparator_or_combination(self):
        q = rq("Aspirin reduces inflammation.")
        self.assertEqual((q["comparator_compounds"], q["combination_components"]), ([], []))


class AmbiguityAndUnresolved(unittest.TestCase):
    def reasons(self, text):
        return {u["text"].casefold(): u["reason"] for u in rq(text)["ambiguous_or_unresolved"]}

    def test_ambiguous_abbreviation_is_not_resolved(self):
        result = route_query("What is ASA used for?")
        self.assertEqual(result.compounds, [])
        self.assertIn("asa", self.reasons("What is ASA used for?"))
        self.assertTrue(result.is_ambiguous)

    def test_drug_class_is_not_a_compound(self):
        result = route_query("Do statins reduce inflammation?")
        self.assertEqual(result.compounds, [])
        self.assertIn("statins", self.reasons("Do statins reduce inflammation?"))

    def test_non_chemical_words_in_compound_position_are_reported_not_extracted(self):
        result = route_query("Compare cats and dogs")
        self.assertEqual(result.compounds, [])
        self.assertEqual(set(self.reasons("Compare cats and dogs")), {"cats", "dogs"})

    def test_unknown_but_chemically_shaped_names_are_extracted_unverified(self):
        q = rq("Compare zorbexamide and quillmycin for binding affinity.")
        self.assertEqual(q["requested_compounds"], ["zorbexamide", "quillmycin"])
        self.assertTrue(all(not e["verified"] and e["relation"] == "unverified" for e in q["entities"]))
        self.assertEqual(q["canonical_compounds"], {})

    def test_several_candidate_parents_leave_parent_unresolved(self):
        result = route_query("Adding fluorine to aspirin or ibuprofen improves potency.")
        self.assertIsNone(result.parent_compound)
        self.assertIn("parent_compound", result.research_query["missing_information"])
        self.assertEqual(result.compounds, ["aspirin", "ibuprofen"])

    def test_generic_target_is_not_a_compound(self):
        result = route_query("Introducing fluorine into a molecule can improve metabolic stability.")
        self.assertEqual(result.compounds, [])
        self.assertIsNone(result.parent_compound)
        self.assertEqual(result.proposed_modification, "fluorination")
        self.assertIn("parent_compound", result.research_query["missing_information"])

    def test_pronouns_and_previous_run_references_do_not_leak_compounds(self):
        route_query("What is aspirin?")
        result = route_query("Does it reduce inflammation?")
        self.assertEqual(result.compounds, [])


class Negation(unittest.TestCase):
    def test_negated_direction(self):
        for text in ("Fluorinated aspirin does not improve anti-inflammatory activity.",
                     "Adding fluorine to aspirin fails to improve anti-inflammatory activity.",
                     "Aspirin shows no improvement in anti-inflammatory activity."):
            with self.subTest(text):
                hypothesis = rq(text)["hypothesis"]
                self.assertTrue(hypothesis["negated"])
                self.assertEqual(hypothesis["direction"], "no_effect")

    def test_no_effect_statement(self):
        hypothesis = rq("Fluorine has no effect on aspirin potency.")["hypothesis"]
        self.assertEqual((hypothesis["direction"], hypothesis["negated"]), ("no_effect", True))

    def test_negated_modification_is_not_proposed(self):
        for text in ("Does non-fluorinated aspirin reduce inflammation?",
                     "Aspirin without fluorine reduces inflammation.",
                     "Does unfluorinated aspirin reduce inflammation?"):
            with self.subTest(text):
                result = route_query(text)
                self.assertIsNone(result.proposed_modification)
                self.assertNotEqual(result.intent_type, INTENT_CHEMICAL_MODIFICATION)
                self.assertIn("fluorination", result.research_query["negated_modifications"])

    def test_affirmative_is_not_negated(self):
        self.assertFalse(rq("Fluorinated aspirin improves anti-inflammatory activity.")["hypothesis"]["negated"])


class ChemicalModifications(unittest.TestCase):
    def mod(self, text):
        return rq(text)["modification"]

    def test_addition_vs_substitution_vs_removal(self):
        add = self.mod("Adding a fluorine group to aspirin improves potency.")
        sub = self.mod("Replacing the acetyl group of aspirin with fluorine improves potency.")
        remove = self.mod("Removing the acetyl group from aspirin decreases platelet aggregation.")
        self.assertEqual(add["operation"], "addition")
        self.assertEqual((sub["operation"], sub["removed_group"], sub["group"]), ("substitution", "acetyl", "fluorine"))
        self.assertEqual((remove["operation"], remove["removed_group"]), ("removal", "acetyl"))

    def test_substituting_for_an_existing_group(self):
        sub = self.mod("Substituting a fluorine for the acetyl group in aspirin enhances stability.")
        self.assertEqual((sub["operation"], sub["removed_group"], sub["group"]), ("substitution", "acetyl", "fluorine"))

    def test_other_modification_types(self):
        self.assertEqual(self.mod("Methylation of paracetamol reduces hepatotoxicity.")["name"], "methylation")
        self.assertEqual(self.mod("Adding a chlorine atom to ibuprofen improves potency.")["name"], "chlorination")
        self.assertEqual(self.mod("Esterification of naproxen improves bioavailability.")["name"], "esterification")

    def test_position_is_only_reported_when_stated(self):
        self.assertEqual(self.mod("Adding fluorine to aspirin improves potency.")["position"], "unspecified")
        self.assertEqual(self.mod("Adding fluorine at the 4-position of ibuprofen reduces toxicity.")["position"], "4")
        self.assertEqual(self.mod("Fluorination of aspirin at the para position enhances COX-2 binding affinity.")["position"], "para")
        # a number elsewhere in the query is not a substitution position
        self.assertEqual(self.mod("Adding fluorine to aspirin improves potency in 12 patients.")["position"], "unspecified")

    def test_fused_derivative_name(self):
        result = route_query("4-fluoroaspirin vs aspirin on COX-2 binding affinity")
        self.assertEqual(result.parent_compound, "aspirin")
        self.assertEqual(result.research_query["modification"]["position"], "4")
        self.assertEqual(result.compounds, ["aspirin"])

    def test_unrecognised_group_is_kept_verbatim_and_flagged(self):
        result = route_query("Adding a cyclopropyl group to ibuprofen improves potency.")
        self.assertEqual(result.proposed_modification, "cyclopropyl")
        self.assertFalse(result.research_query["modification"]["recognized"])
        self.assertTrue(any("vocabulary" in u["reason"] for u in result.research_query["ambiguous_or_unresolved"]))

    def test_excipient_addition_is_not_a_chemical_modification(self):
        result = route_query("Does adding mannitol to an ibuprofen formulation improve dissolution?")
        self.assertIsNone(result.proposed_modification)
        self.assertTrue(result.research_query["evidence_requirements"]["needs_excipient_information"])


class CompoundLeakagePrevention(unittest.TestCase):
    def test_only_compounds_written_in_the_query_are_extracted(self):
        self.assertEqual(extract_all_compounds("What is aspirin?"), ["aspirin"])
        self.assertEqual(extract_all_compounds("Tell me about caffeine"), ["caffeine"])
        self.assertEqual(route_query("Tell me something interesting about clinical outcomes.").compounds, [])

    def test_no_state_carries_between_runs(self):
        first = route_query("Compare ibuprofen and naproxen for toxicity.")
        second = route_query(ASPIRIN_QUERY)
        self.assertEqual(first.compounds, ["ibuprofen", "naproxen"])
        self.assertEqual(second.compounds, ["aspirin"])
        self.assertEqual(route_query(ASPIRIN_QUERY), second)

    def test_every_requested_compound_is_a_substring_of_the_query(self):
        for query in (ASPIRIN_QUERY, "Compare aspirin and triflusal", "If aspirin is combined with ibuprofen, does it reduce platelets?",
                      "Toxicity of paracetamol", "Does Tylenol cause liver injury?"):
            with self.subTest(query):
                for compound in route_query(query).compounds:
                    self.assertIn(compound, query.casefold())

    def test_related_nsaids_are_not_added_to_an_aspirin_query(self):
        result = route_query("Is aspirin a better anti-inflammatory than other NSAIDs?")
        self.assertEqual(result.compounds, ["aspirin"])
        self.assertIn("nsaids", {u["text"].casefold() for u in result.research_query["ambiguous_or_unresolved"]})


class WorkflowAndRoutingStillCorrect(unittest.TestCase):
    def test_lookup_is_workflow_a(self):
        for text in ("What is aspirin?", "What is the molecular formula of ibuprofen?", "Show the 2D structure of metformin"):
            self.assertEqual(route_query(text).workflow, WORKFLOW_A, text)

    def test_workflow_a_has_empty_hypothesis_fields(self):
        q = rq("What is aspirin?")
        self.assertIsNone(q["modification"])
        self.assertEqual(q["hypothesis"]["direction"], "unspecified")
        self.assertEqual(q["evidence_requirements"]["categories"], [])


class NoModelNoNetwork(unittest.TestCase):
    def test_module_imports_no_model_or_http_client(self):
        code = (
            f"import sys; sys.path.insert(0, {str(ROOT)!r}); import agents.agent0_router as r; r.route_query('Adding fluorine to aspirin improves activity.');"
            "bad=[m for m in ('requests','agents.ollama_client','agents.model_runtime','ollama','urllib3') if m in sys.modules];"
            "print(','.join(bad))"
        )
        done = subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), "")

    def test_routing_performs_no_network_io(self):
        def forbidden(*args, **kwargs):
            raise AssertionError("Agent 0 attempted network access")
        with patch.object(socket.socket, "connect", forbidden), patch.object(socket, "create_connection", forbidden), \
                patch.object(socket, "getaddrinfo", forbidden):
            for query in (ASPIRIN_QUERY, "What is aspirin?", "Compare aspirin and triflusal", ""):
                route_query(query)

    def test_no_planner_module_remains(self):
        self.assertFalse((ROOT / "agents" / "research_planner.py").exists())

    def test_routing_is_fast(self):
        started = time.perf_counter()
        for _ in range(200):
            route_query(ASPIRIN_QUERY)
        average_ms = (time.perf_counter() - started) * 1000 / 200
        self.assertLess(average_ms, 25.0, f"average {average_ms:.1f} ms per query")


if __name__ == "__main__":
    unittest.main()
