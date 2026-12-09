import unittest
from unittest.mock import Mock

import requests

from agents.contracts import Agent3Input
from agents.literature_verification_agent import LiteratureRecord, LiteratureVerificationAgent
from agents.retrieval.source_record import EvidencePackage


def record():
    return LiteratureRecord(
        provider="Europe PMC", title="Paracetamol study", authors=["A Author"], year="2024",
        journal="Example Journal", doi="10.1234/example", pmid="12345", pmcid="PMC123",
        abstract="Experimental result about liver metabolism.", source_url="https://example.test/paper",
        open_access=True, license="CC BY", source_id="pmid:12345",
    )


def handoff(claims=None, agent2_failure=None):
    run_id = "run-123"
    pkg = EvidencePackage(
        original_hypothesis="What is the mechanism of paracetamol?",
        router_extraction={"compounds": ["paracetamol"]}, compounds={}, run_id=run_id,
    )
    return Agent3Input(
        run_id=run_id, original_hypothesis=pkg.original_hypothesis, evidence_package=pkg,
        agent2_summary={} if claims else None, agent2_claims=claims or (),
        agent2_failure=agent2_failure,
    )


class Agent3Tests(unittest.TestCase):
    def make_agent(self, pubmed=None, europe=None):
        agent = LiteratureVerificationAgent(session=Mock(), min_interval=0)
        agent._search_pubmed = Mock(return_value=list(pubmed or []))
        agent._search_europe_pmc = Mock(return_value=list(europe or []))
        return agent

    def test_query_drops_question_and_corpus_stopwords(self):
        query = LiteratureVerificationAgent._query(
            "What is the molecular formula listed in the local chemical record for paracetamol?",
            compound_name="paracetamol",
        )
        self.assertIn('"molecular"', query)
        self.assertIn('"formula"', query)
        self.assertEqual(query.count("paracetamol"), 1)
        for noise in ('"the"', '"listed"', '"local"', '"record"'):
            self.assertNotIn(noise, query)

    def test_fluorination_hypothesis_query_uses_modification_and_requested_endpoints(self):
        query = LiteratureVerificationAgent._query(
            "Introducing fluorine into a molecule can improve metabolic stability, binding affinity or pharmacokinetic properties."
        )
        self.assertIn('"fluorination"', query)
        self.assertIn('"metabolic stability"', query)
        self.assertIn('"binding affinity"', query)
        self.assertIn('"pharmacokinetics"', query)
        self.assertNotIn('"introducing"', query)
        self.assertNotIn('"molecule"', query)

    def test_three_search_paths_are_separate_and_run_scoped(self):
        agent = self.make_agent(pubmed=[record()], europe=[record()])
        result = agent.verify(handoff([{"claim_id": "c1", "text": "paracetamol liver metabolism", "evidence_ids": []}]))
        self.assertEqual(result.status, "CLAIM_VERIFICATION_COMPLETED")
        self.assertEqual(result.original_hypothesis_search.path_type, "ORIGINAL_HYPOTHESIS")
        self.assertEqual(len(result.claim_searches), 1)
        self.assertEqual(result.claim_searches[0].path_type if hasattr(result.claim_searches[0], "path_type") else "CLAIM", "CLAIM")
        self.assertEqual(len(result.counter_evidence_searches), 2)
        self.assertEqual(result.counter_evidence_searches[0].path_type, "COUNTER_EVIDENCE")
        self.assertTrue(all(item["run_id"] == "run-123" for item in result.claim_searches[0].records))
        self.assertTrue(result.claim_searches[0].records[0]["evidence_id"].startswith("run-123:agent3:"))
        self.assertEqual(result.claim_searches[0].records[0]["license"], "CC BY")
        self.assertEqual(result.claim_searches[0].records[0]["provider_provenance"], ["Europe PMC", "PubMed"])
        self.assertFalse(result.claim_searches[0].records[0]["full_text_downloaded"])
        self.assertEqual(agent._search_pubmed.call_count, 4)
        self.assertEqual(agent._search_europe_pmc.call_count, 4)

    def test_no_records_is_distinguished_from_provider_failure(self):
        agent = self.make_agent()
        result = agent.verify(handoff([{"claim_id": "c1", "text": "unusual paracetamol formulation", "evidence_ids": []}]), max_attempts=1)
        self.assertEqual(result.claims[0].status, "NO_RECORDS")
        self.assertEqual(result.status, "CLAIM_VERIFICATION_COMPLETED")
        self.assertEqual(result.claim_path_status, "CLAIM_VERIFICATION_COMPLETED")

    def test_provider_errors_are_safely_recorded_without_request_details(self):
        agent = self.make_agent()
        agent._search_pubmed.side_effect = requests.Timeout("secret-url-with-key")
        result = agent.verify(handoff([{"claim_id": "c1", "text": "paracetamol mechanism", "evidence_ids": []}]), max_attempts=1)
        self.assertEqual(result.claims[0].status, "PARTIAL")
        self.assertEqual(result.status, "PARTIALLY_COMPLETED")
        self.assertEqual(result.claim_path_status, "PARTIALLY_COMPLETED")
        self.assertIn("PubMed", result.claims[0].provider_errors)
        self.assertNotIn("secret-url", str(result))

    def test_five_query_attempts_are_recorded_for_a_relevant_claim_with_no_results(self):
        agent = self.make_agent()
        result = agent.verify(handoff([{
            "claim_id": "c1", "text": "Paracetamol mechanism involves selective COX pathway inhibition", "evidence_ids": [],
        }]), compound_name="paracetamol", max_attempts=5)
        self.assertEqual(result.claims[0].status, "NO_RECORDS")
        self.assertEqual(result.claims[0].attempt_count, 5)
        self.assertEqual(len(result.claims[0].query_history), 5)

    def test_hypothesis_and_counter_paths_run_when_there_are_no_valid_claims(self):
        agent = self.make_agent()
        result = agent.verify(handoff())
        self.assertEqual(result.status, "HYPOTHESIS_SEARCH_COMPLETED")
        self.assertEqual(result.claim_path_status, "SKIPPED_NO_VALID_CLAIMS")
        self.assertIsNotNone(result.original_hypothesis_search)
        self.assertEqual(len(result.counter_evidence_searches), 1)
        self.assertEqual(agent._search_pubmed.call_count, 2)
        self.assertEqual(agent._search_europe_pmc.call_count, 2)

    def test_counter_evidence_ablation_is_partial_and_does_not_report_absence(self):
        agent = self.make_agent()
        agent.counter_evidence_enabled = False

        result = agent.verify(handoff())

        self.assertEqual(result.status, "PARTIALLY_COMPLETED")
        self.assertEqual(result.claim_path_status, "SKIPPED_NO_VALID_CLAIMS")
        self.assertEqual(result.counter_evidence_searches, [])
        self.assertTrue(any("disabled" in warning.casefold() for warning in result.warnings))
        self.assertEqual(agent._search_pubmed.call_count, 1)
        self.assertEqual(agent._search_europe_pmc.call_count, 1)

    def test_agent2_failure_keeps_hypothesis_search_separate_from_claim_verification(self):
        agent = self.make_agent(pubmed=[record()], europe=[record()])
        result = agent.verify(handoff(agent2_failure="Agent2OutputInvalid"))

        self.assertEqual(result.status, "HYPOTHESIS_SEARCH_COMPLETED")
        self.assertEqual(result.claim_path_status, "SKIPPED_NO_VALID_CLAIMS")
        self.assertEqual(result.claims, [])
        self.assertEqual(result.original_hypothesis_search.status, "RECORDS_FOUND")
        self.assertEqual(len(result.original_hypothesis_search.records), 1)
        self.assertEqual(len(result.counter_evidence_searches), 1)
        self.assertEqual(result.counter_evidence_searches[0].status, "RECORDS_FOUND")
        self.assertEqual(agent._search_pubmed.call_count, 2)
        self.assertEqual(agent._search_europe_pmc.call_count, 2)

    def test_unavailable_hypothesis_and_claim_paths_are_not_reported_as_completed(self):
        agent = self.make_agent()
        agent._search_pubmed.side_effect = requests.Timeout("timeout")
        agent._search_europe_pmc.side_effect = requests.Timeout("timeout")
        result = agent.verify(handoff([{"claim_id": "c1", "text": "paracetamol mechanism", "evidence_ids": []}]), max_attempts=1)
        self.assertEqual(result.status, "UNAVAILABLE")
        self.assertEqual(result.claim_path_status, "UNAVAILABLE")

    def test_empty_agent2_claims_mark_hypothesis_done_but_claim_path_skipped(self):
        agent = self.make_agent(pubmed=[record()], europe=[record()])
        result = agent.verify(handoff())
        self.assertEqual(result.status, "HYPOTHESIS_SEARCH_COMPLETED")
        self.assertEqual(result.claim_path_status, "SKIPPED_NO_VALID_CLAIMS")
        self.assertEqual(result.claim_searches, [])


if __name__ == "__main__":
    unittest.main()
