import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from agents.contracts import Agent4Input
from agents.judge_agent import JudgeAgent
from agents.judge_scoring import score_claims
from agents.ollama_client import JUDGE_MODEL
from agents.retrieval.source_record import EvidencePackage, make_source_record

RUN = "score-run"
SENT_SUPPORT = "Fluorination of aspirin increased its anti-inflammatory activity by 40% in a randomized murine trial."
SENT_BACKGROUND = "Aspirin inhibits cyclooxygenase and reduces prostaglandin synthesis in patients with inflammation."
QUESTION = "Adding a fluorine group to aspirin improves anti-inflammatory activity."
ROUTER = {"compounds": ["aspirin"], "intent_type": "CHEMICAL_MODIFICATION", "proposed_modification": "fluorination",
          "modification": {"name": "fluorination", "group": "fluorine"}, "pharmacological_endpoint": "anti-inflammatory activity",
          "endpoints": ["anti-inflammatory activity"]}


def rec(title, content, category, stance="neutral", provider="pubmed"):
    return make_source_record(provider=provider, source_url="https://example.test/" + title.replace(" ", "-"),
                              title=title, content=content, compound_name="aspirin", run_id=RUN,
                              relevance_category=category, stance=stance)


def a3_claim(claim_id, status="RECORDS_FOUND", records=1, sup=0, con=0):
    return SimpleNamespace(claim_id=claim_id, status=status, records=[{"evidence_id": f"a3-{i}"} for i in range(records)],
                           supporting_records=[{}] * sup, contradicting_records=[{}] * con, provider_errors={})


def registry_of(*records):
    out = {}
    for r in records:
        d = {k: getattr(r, k, None) for k in ("provider", "title", "content", "relevance_category", "stance",
                                             "experimental_model", "species", "study_type")}
        d.update(evidence_id=r.record_id, source_title=r.title, text=r.content)
        out[r.record_id] = d
    return out


class ScoreClaimsTests(unittest.TestCase):
    def score(self, claims, records, a3, status="CLAIM_VERIFICATION_COMPLETED"):
        return score_claims(question=QUESTION, claims=claims, registry=registry_of(*records), agent3_claims=a3,
                            agent3_status=status, router_scope=ROUTER, compound_name="aspirin")

    def test_direct_supported_claim_scores_high_and_is_supported(self):
        direct = rec("Fluoroaspirin trial", SENT_SUPPORT, "EXACT_DIRECT_EVIDENCE", "supporting")
        result = self.score([{"claim_id": "c1", "text": SENT_SUPPORT, "evidence_ids": [direct.record_id]}],
                            [direct], [a3_claim("c1", sup=2)])
        claim = result["claims"]["c1"]
        self.assertEqual(claim["outcome"], "SUPPORTED")
        self.assertGreaterEqual(claim["evs"], 90)
        self.assertGreaterEqual(claim["ars"], 80)
        self.assertEqual(claim["relations"][0]["relation"], "RELEVANT_SUPPORTING")

    def test_rediscovered_paper_is_not_a_second_source_in_fallback_scoring(self):
        direct = rec("Example", SENT_SUPPORT, "EXACT_DIRECT_EVIDENCE", "supporting")
        search = a3_claim("c1")
        search.records[0]["rediscovered_agent1_source"] = True
        search.supporting_records = search.records
        result = self.score([{"claim_id": "c1", "text": SENT_SUPPORT, "evidence_ids": [direct.record_id]}],
                            [direct], [search])
        claim = result["claims"]["c1"]
        self.assertEqual(claim["agent3"]["supporting"], 0)
        self.assertEqual(claim["outcome"], "INSUFFICIENT_EVIDENCE")

    def test_background_only_claim_is_neutral_with_modification_cap_on_ars(self):
        background = rec("Aspirin mechanism", SENT_BACKGROUND, "INDIRECT_MECHANISTIC_EVIDENCE")
        result = self.score([{"claim_id": "c1", "text": SENT_BACKGROUND, "evidence_ids": [background.record_id]}],
                            [background], [a3_claim("c1", records=3)])
        claim = result["claims"]["c1"]
        self.assertEqual(claim["outcome"], "NEUTRAL")
        self.assertLessEqual(claim["ars"], 50)  # the claim never mentions the requested modification
        self.assertEqual(claim["ars_cap"], 50)
        self.assertLess(claim["evs"], 70)
        modification = next(c for c in result["rs_components"] if c["component_id"] == "modification_combination")
        self.assertLessEqual(modification["value"], 1)

    def test_contradiction_label_without_opposing_source_text_is_not_contradiction(self):
        direct = rec("Fluoroaspirin trial", SENT_SUPPORT, "EXACT_DIRECT_EVIDENCE", "contradicting")
        result = self.score([{"claim_id": "c1", "text": SENT_SUPPORT, "evidence_ids": [direct.record_id]}],
                            [direct], [a3_claim("c1", con=1)])
        claim = result["claims"]["c1"]
        self.assertNotEqual(claim["outcome"], "CONTRADICTED")
        self.assertFalse(claim["evidence_eligibility"][direct.record_id]["contradiction_eligible"])

    def test_open_comparison_does_not_treat_any_source_as_contradictory(self):
        question = "Compare aspirin and triflusal for anti-inflammatory activity."
        router = {"compounds": ["aspirin", "triflusal"], "intent_type": "COMPOUND_COMPARISON",
                  "endpoints": ["anti-inflammatory activity"]}
        source = rec("Aspirin study", "RESULTS: Aspirin reduced inflammatory markers in mice.",
                     "EXACT_DIRECT_EVIDENCE", "contradicting")
        result = score_claims(
            question=question,
            claims=[{"claim_id": "c1", "text": "Aspirin reduced inflammatory markers in mice.", "evidence_ids": [source.record_id]}],
            registry=registry_of(source), agent3_claims=[a3_claim("c1", records=1, con=1)],
            agent3_status="CLAIM_VERIFICATION_COMPLETED", router_scope=router,
        )
        claim = result["claims"]["c1"]
        self.assertEqual(claim["outcome"], "INSUFFICIENT_EVIDENCE")
        self.assertTrue(claim["evidence_eligibility"][source.record_id]["open_ended_comparison"])
        self.assertFalse(claim["evidence_eligibility"][source.record_id]["all_requested_entities_present"])
        self.assertFalse(claim["evidence_eligibility"][source.record_id]["contradiction_eligible"])

    def test_comparison_requires_finding_with_both_requested_entities_and_endpoint(self):
        question = "Compare aspirin and triflusal for anti-inflammatory activity."
        router = {"compounds": ["aspirin", "triflusal"], "intent_type": "COMPOUND_COMPARISON",
                  "endpoints": ["anti-inflammatory activity"]}
        source = rec("Comparison", "RESULTS: Aspirin and triflusal had no significant difference in anti-inflammatory activity.",
                     "EXACT_DIRECT_EVIDENCE", "neutral")
        registry = registry_of(source)
        registry[source.record_id]["evidence_directness"] = "direct"
        result = score_claims(
            question=question,
            claims=[{"claim_id": "c1", "text": source.content, "evidence_ids": [source.record_id]}],
            registry=registry, agent3_claims=[a3_claim("c1", records=1)],
            agent3_status="CLAIM_VERIFICATION_COMPLETED", router_scope=router,
        )
        self.assertEqual(result["claims"]["c1"]["evidence_eligibility"][source.record_id]["status"], "DIRECT_ELIGIBLE")
        self.assertFalse(result["claims"]["c1"]["evidence_eligibility"][source.record_id]["contradiction_eligible"])

    def test_mixed_when_agent1_supports_and_agent3_contradicts_only(self):
        direct = rec("Fluoroaspirin trial", SENT_SUPPORT, "EXACT_DIRECT_EVIDENCE", "supporting")
        result = self.score([{"claim_id": "c1", "text": SENT_SUPPORT, "evidence_ids": [direct.record_id]}],
                            [direct], [a3_claim("c1", con=1)])
        self.assertEqual(result["claims"]["c1"]["outcome"], "MIXED_EVIDENCE")

    def test_invented_citation_and_unavailable_verification_are_never_scored_as_support(self):
        direct = rec("Fluoroaspirin trial", SENT_SUPPORT, "EXACT_DIRECT_EVIDENCE", "supporting")
        invented = self.score([{"claim_id": "c1", "text": "Fluorination triples potency in rats.",
                                "evidence_ids": [direct.record_id]}], [direct], [a3_claim("c1", sup=2)])
        self.assertEqual(invented["claims"]["c1"]["outcome"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(invented["claims"]["c1"]["relations"][0]["relation"], "UNRELATED")
        unavailable = self.score([{"claim_id": "c1", "text": SENT_SUPPORT, "evidence_ids": [direct.record_id]}],
                                 [direct], [a3_claim("c1", status="UNAVAILABLE", records=0)], status="UNAVAILABLE")
        self.assertEqual(unavailable["claims"]["c1"]["outcome"], "VERIFICATION_UNAVAILABLE")

    def test_scores_are_bounded_and_deterministic(self):
        direct = rec("Fluoroaspirin trial", SENT_SUPPORT, "EXACT_DIRECT_EVIDENCE", "supporting")
        args = ([{"claim_id": "c1", "text": SENT_SUPPORT, "evidence_ids": [direct.record_id]}], [direct], [a3_claim("c1", sup=1)])
        first, second = self.score(*args), self.score(*args)
        self.assertEqual(first["claims"], second["claims"])
        for value in (first["evs"], first["ars"]):
            self.assertTrue(0 <= value <= 100)


class JudgeReturnsScoresTests(unittest.TestCase):
    """The regression from the field: an unusable Judge model response must still yield evidence-derived scores."""

    def handoff(self, record, claim_text, a3):
        package = EvidencePackage(original_hypothesis=QUESTION, router_extraction=ROUTER, compounds={}, run_id=RUN,
                                  related_studies=[record])
        findings = SimpleNamespace(
            run_id=RUN, status="CLAIM_VERIFICATION_COMPLETED", claims=[a3], claim_searches=[a3],
            counter_evidence_searches=[], original_hypothesis_search=None,
            agent1_evidence_checks=[{"claim_id": "c1", "status": "GROUNDED_IN_AGENT1_EVIDENCE",
                                     "records": [{"evidence_id": record.record_id, "claim_grounded_in_text": True}]}])
        return Agent4Input(run_id=RUN, original_hypothesis=QUESTION, evidence_package=package, agent2_summary={},
                           agent2_claims=[{"claim_id": "c1", "text": claim_text, "claim_type": "finding",
                                           "evidence_ids": [record.record_id]}], agent3_findings=findings)

    def degenerate_client(self):
        bad = {"claims": [{"claim_id": "c1", "scientific_outcome": "NOT_EVALUABLE", "rationale": "x",
                           "evidence_ids": [], "evidence_relations": []}],
               "rs_components": [{"component_id": "compound_identity", "value": None, "evidence_ids": [],
                                  "rationale": "x", "assessment_status": "NOT_EVALUABLE"}] * 7,
               "scientific_audit": [], "answer": ""}
        client = Mock()
        client.chat.return_value = SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(bad), raw={"done": True})
        return client

    def test_invalid_model_output_still_produces_rs_evs_ars_and_withholds_approval(self):
        record = rec("Aspirin mechanism", SENT_BACKGROUND, "INDIRECT_MECHANISTIC_EVIDENCE")
        result = JudgeAgent(self.degenerate_client()).evaluate(
            self.handoff(record, SENT_BACKGROUND, a3_claim("c1", records=3)), compound_name="aspirin")
        self.assertNotEqual(result.status, "APPROVED")
        self.assertIsNotNone(result.relevance_score)
        self.assertLessEqual(result.relevance_score, 50)  # modification not documented -> RS gate
        self.assertGreater(result.evidence_validation_score, 0)
        self.assertGreater(result.answer_relevance_score, 0)
        self.assertEqual(result.claims[0].claim_verdict, "NEUTRAL")
        self.assertGreater(result.claims[0].evidence_validation_score, 0)
        breakdown = result.score_breakdown
        self.assertIn("evs_ars", breakdown)
        self.assertIn("reason", breakdown["decision_score"])  # DS undefined, and the reason is stated
        self.assertIsNone(result.decision_score)
        self.assertTrue(any("deterministically" in r for r in result.reasons))
        self.assertTrue(result.scientific_audit)

    def test_direct_supported_claim_yields_ds_even_when_model_output_is_invalid(self):
        record = rec("Fluoroaspirin trial", SENT_SUPPORT, "EXACT_DIRECT_EVIDENCE", "supporting")
        result = JudgeAgent(self.degenerate_client()).evaluate(
            self.handoff(record, SENT_SUPPORT, a3_claim("c1", sup=2)), compound_name="aspirin")
        self.assertEqual(result.claims[0].scientific_outcome, "SUPPORTED")
        self.assertEqual(result.decision_score, 100)
        self.assertGreaterEqual(result.evidence_validation_score, 90)
        self.assertNotEqual(result.status, "APPROVED")  # approval needs a valid model adjudication
        self.assertGreater(result.relevance_score, 50)

    def test_model_unavailable_still_scores(self):
        from agents.ollama_client import OllamaUnavailable
        client = Mock()
        client.chat.side_effect = OllamaUnavailable("down")
        record = rec("Aspirin mechanism", SENT_BACKGROUND, "INDIRECT_MECHANISTIC_EVIDENCE")
        result = JudgeAgent(client).evaluate(self.handoff(record, SENT_BACKGROUND, a3_claim("c1", records=3)),
                                             compound_name="aspirin")
        self.assertIsNotNone(result.relevance_score)
        self.assertGreater(result.evidence_validation_score, 0)


if __name__ == "__main__":
    unittest.main()


class UngroundedClaimRsTests(unittest.TestCase):
    def test_claim_not_found_in_cited_records_gets_zero_relevance_not_inflated(self):
        record = rec("Cardiovascular aspirin review", "Aspirin lowers cardiovascular events in patients, reducing risk by 20%.",
                     "EXACT_DIRECT_EVIDENCE", "supporting")
        registry = registry_of(record)
        result = score_claims(
            question="What clinical evidence supports low-dose aspirin to prevent cardiovascular events?",
            claims=[{"claim_id": "c1", "text": "Aspirin has a chemopreventive effect against colorectal cancer.",
                     "evidence_ids": [record.record_id]}],
            registry=registry, agent3_claims=[a3_claim("c1", sup=4, records=4)],
            agent3_status="CLAIM_VERIFICATION_COMPLETED", router_scope={"compounds": ["aspirin"]}, compound_name="aspirin")
        self.assertEqual(result["claims"]["c1"]["outcome"], "INSUFFICIENT_EVIDENCE")
        values = {c["component_id"]: c["value"] for c in result["rs_components"]}
        self.assertEqual(values["objective_endpoint"], 0)
        self.assertEqual(values["compound_identity"], 0)
        self.assertEqual(values["claim_finding_correspondence"], 0)
        self.assertLessEqual(result["claims"]["c1"]["evs"], 40)


class FullyCoveredEvidenceMustYieldClaims(unittest.TestCase):
    """Regression guard for the 2026-12-27 failure class.

    Live runs abstained on every query while the deterministic coverage controller reported every
    requirement MET over five to seven EXACT_DIRECT_EVIDENCE records. Agent 2 discarded all of it because
    the evidence-only fallback was skipped whenever ChemLLM returned a well-formed empty claims array, and
    because that fallback only accepted sentences from abstracts with labelled RESULTS sections.

    A run holding direct evidence that answers the question must never return zero claims.
    """

    QUESTION = "Is ibuprofen more effective than paracetamol for acute postoperative dental pain?"
    STRUCTURED = ("OBJECTIVE: To compare analgesics. METHODS: A randomised trial in 200 adults. "
                  "RESULTS: Ibuprofen reduced pain scores significantly more than paracetamol at 6 hours.")
    UNSTRUCTURED = ("Ibuprofen 400 mg was compared with paracetamol 1000 mg after third molar surgery. "
                    "Ibuprofen significantly reduced pain intensity compared with paracetamol at 6 hours.")

    def _evidence(self, text):
        return [{"evidence_id": "e1", "provider": "pubmed", "source_title": "Analgesic trial", "text": text,
                 "relevance_category": "EXACT_DIRECT_EVIDENCE", "stance": "supporting",
                 "compound_name": "ibuprofen"}]

    def _interpret(self, text, content):
        from agents.chemistry_pharmacology_agent import ChemistryPharmacologyAgent
        client = Mock()
        client.chat.return_value = SimpleNamespace(model="m", content=content, raw={"done": True})
        evidence = self._evidence(text)
        package = {"run_id": "r1", "router_extraction": {"compounds": ["ibuprofen", "paracetamol"]},
                   "direct_studies": evidence, "missing_evidence": []}
        return ChemistryPharmacologyAgent(client).interpret(
            self.QUESTION, evidence, compound_name="ibuprofen",
            compound_names=["ibuprofen", "paracetamol"], evidence_package=package, run_id="r1")

    def test_empty_model_claims_array_does_not_discard_direct_evidence(self):
        result = self._interpret(self.STRUCTURED, json.dumps({"summary": "", "claims": []}))
        self.assertTrue(result.claims, "a well-formed empty claims array must not discard direct evidence")
        self.assertEqual(result.structured_summary["generation_mode"], "EXTRACTIVE_FROM_AGENT1_EVIDENCE")
        self.assertIn(result.claims[0]["text"], self.STRUCTURED)

    def test_unstructured_abstract_still_yields_a_reported_finding(self):
        result = self._interpret(self.UNSTRUCTURED, json.dumps({"summary": "", "claims": []}))
        self.assertTrue(result.claims, "an abstract without RESULTS: labels must still yield findings")
        self.assertIn(result.claims[0]["text"], self.UNSTRUCTURED)
        self.assertEqual(result.claims[0]["evidence_ids"], ["e1"])

    def test_invalid_model_json_does_not_discard_direct_evidence(self):
        result = self._interpret(self.UNSTRUCTURED, "not json at all")
        self.assertTrue(result.claims)
        self.assertEqual(result.claims[0]["generation_mode"], "EXTRACTIVE_FROM_AGENT1_EVIDENCE")

    def test_objectives_and_methods_are_never_reported_as_findings(self):
        from agents.chemistry_pharmacology_agent import ChemistryPharmacologyAgent as A
        objectives = ("We aimed to compare ibuprofen with paracetamol. "
                      "This study was designed to enrol 200 adults.")
        self.assertEqual(A._candidate_finding_sentences(objectives), [])
        recovered = A._candidate_finding_sentences(self.UNSTRUCTURED)
        self.assertTrue(any("significantly reduced" in s for s in recovered))

    def test_labelled_results_section_is_still_preferred(self):
        from agents.chemistry_pharmacology_agent import ChemistryPharmacologyAgent as A
        recovered = A._candidate_finding_sentences(self.STRUCTURED)
        self.assertTrue(recovered)
        self.assertFalse(any("OBJECTIVE" in s or "METHODS" in s for s in recovered))


class ExtractedClaimsAreCleanSentences(unittest.TestCase):
    def test_leading_structured_abstract_label_is_stripped(self):
        from agents.chemistry_pharmacology_agent import ChemistryPharmacologyAgent
        text = ("AREAS COVERED: Aspirin significantly reduced recurrent cardiovascular events in treated patients.")
        evidence = [{"evidence_id": "e1", "provider": "pubmed", "source_title": "Aspirin review", "text": text,
                     "relevance_category": "EXACT_DIRECT_EVIDENCE", "stance": "supporting", "compound_name": "aspirin"}]
        client = Mock()
        client.chat.return_value = SimpleNamespace(model="m", content=json.dumps({"summary": "", "claims": []}), raw={"done": True})
        result = ChemistryPharmacologyAgent(client).interpret(
            "Does aspirin reduce recurrent cardiovascular events?", evidence, compound_name="aspirin",
            compound_names=["aspirin"],
            evidence_package={"run_id": "r1", "router_extraction": {"compounds": ["aspirin"]},
                              "direct_studies": evidence, "missing_evidence": []}, run_id="r1")
        self.assertTrue(result.claims)
        self.assertFalse(result.claims[0]["text"].startswith("AREAS COVERED"))
        self.assertTrue(result.claims[0]["text"].startswith("Aspirin"))
