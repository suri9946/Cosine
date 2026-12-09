"""Unit tests for Agent 1 Multi-Source Retrieval Orchestrator."""

import unittest
from unittest.mock import MagicMock, patch

import requests

from agents.agent0_router import WORKFLOW_B, route_query
from agents.knowledge_agent import KnowledgeAgent
from agents.literature_verification_agent import LiteratureRecord
from agents.retrieval.source_record import SourceRecord
from agents.retrieval.source_record import SourceRecord


class KnowledgeAgentV2Tests(unittest.TestCase):
    def test_planned_concepts_extend_related_search_without_promoting_direct_coverage(self):
        mock_lit = MagicMock()
        mock_lit._search_pubmed.return_value = []
        mock_lit._search_europe_pmc.return_value = []
        fake_pubchem = {"found": False, "status": "NOT_FOUND", "compound_name": "aspirin"}
        fake_dailymed = {"label_status": "EMPTY_RESULTS", "drug_name": "aspirin"}
        router_result = {
            "compounds": ["aspirin"],
            "proposed_effects": [],
            "targets_pathways": [],
            "excipients": [],
            "proposed_modification": None,
            "research_plan": {"retrieval_concepts": ["patient group"]},
        }
        agent = KnowledgeAgent(literature_agent=mock_lit, top_k=5)

        with patch("agents.knowledge_agent.lookup_compound", return_value=fake_pubchem), \
             patch("agents.knowledge_agent.get_drug_label", return_value=fake_dailymed):
            result = agent.retrieve(
                "Could aspirin response matter?", "aspirin", intent_type="HYPOTHESIS_TEST",
                workflow=WORKFLOW_B, router_result=router_result, run_id="planner-query-test",
            )

        queries = [str(call.args[0]) for call in mock_lit._search_pubmed.call_args_list]
        self.assertTrue(any('"aspirin" AND "patient group"' in query for query in queries))
        self.assertFalse(result.evidence_package.coverage.direct_evidence_found)

    def test_kg_ablation_is_explicit_and_does_not_run_graph_fallback(self):
        mock_lit = MagicMock()
        mock_lit._search_pubmed.return_value = []
        mock_lit._search_europe_pmc.return_value = []
        agent = KnowledgeAgent(literature_agent=mock_lit, top_k=5, enable_kg_fallback=False)
        fake_pubchem = {"found": False, "status": "NOT_FOUND", "compound_name": "aspirin"}
        fake_dailymed = {"label_status": "EMPTY_RESULTS", "drug_name": "aspirin"}

        with patch("agents.knowledge_agent.lookup_compound", return_value=fake_pubchem), \
             patch("agents.knowledge_agent.get_drug_label", return_value=fake_dailymed):
            result = agent.retrieve(
                "Adding fluorine to aspirin improves anti-inflammatory activity.",
                "aspirin", workflow=WORKFLOW_B,
            )

        self.assertFalse(result.evidence_package.coverage.graph_fallback_triggered)
        self.assertEqual(result.evidence_package.kg_fallback_status, "DISABLED_BY_EXPERIMENT")
        self.assertEqual(result.evidence_package.kg_guided_studies, [])

    def test_orchestrator_selects_deduplicates_ranks_and_isolates_failures(self):
        mock_lit = MagicMock()
        mock_lit._search_pubmed.return_value = [
            LiteratureRecord(
                provider="PubMed",
                title="Aspirin COX inhibition study",
                authors=["Smith J"],
                year="2024",
                journal="J Pharmacol",
                doi="10.1000/test",
                pmid="123456",
                pmcid="",
                abstract="Aspirin irreversibly inhibits cyclooxygenase-1.",
                source_url="https://pubmed.ncbi.nlm.nih.gov/123456/",
                open_access=True,
                license="CC-BY",
            )
        ]
        # Duplicate PMID from Europe PMC should be deduplicated
        mock_lit._search_europe_pmc.return_value = [
            LiteratureRecord(
                provider="Europe PMC",
                title="Aspirin COX inhibition study",
                authors=["Smith J"],
                year="2024",
                journal="J Pharmacol",
                doi="10.1000/test",
                pmid="123456",
                pmcid="PMC999",
                abstract="Aspirin irreversibly inhibits cyclooxygenase-1.",
                source_url="https://europepmc.org/article/MED/123456",
                open_access=True,
                license="CC-BY",
            )
        ]

        fake_pubchem = {
            "found": True,
            "compound_name": "aspirin",
            "cid": 2244,
            "pubchem_url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244",
            "molecular_formula": "C9H8O4",
            "molecular_weight": 180.16,
            "iupac_name": "2-acetyloxybenzoic acid",
            "canonical_smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
            "synonyms": ["acetylsalicylic acid"],
            "pharmacology_notes": ["Inhibits prostaglandin synthesis."],
            "safety_notes": [],
            "structure_png_b64": None,
        }
        fake_dailymed = {
            "label_status": "UNAVAILABLE",
            "drug_name": "aspirin",
            "message": "No SPL found",
        }

        ka = KnowledgeAgent(literature_agent=mock_lit, top_k=8)
        with patch("agents.knowledge_agent.lookup_compound", return_value=fake_pubchem) as lookup, \
             patch("agents.knowledge_agent.get_drug_label", return_value=fake_dailymed):
            res = ka.retrieve("What is the mechanism of action of aspirin?", "aspirin", workflow="B", run_id="run-test")

        self.assertEqual(res.source_status["pubchem"], "AVAILABLE")
        self.assertEqual(res.source_status["dailymed"], "UNAVAILABLE")
        self.assertEqual(res.source_status["pubmed"], "AVAILABLE")
        self.assertGreaterEqual(len(res.source_records), 3)
        pmids = [r.pmid for r in res.source_records if r.pmid]
        self.assertEqual(len(pmids), 1)
        self.assertIsNotNone(res.evidence_package)
        self.assertTrue(res.graph_data.get("nodes"))
        self.assertEqual(res.evidence_package.run_id, "run-test")
        self.assertTrue(all(record.run_id == "run-test" for record in res.source_records))
        self.assertTrue(all(edge.get("run_id") == "run-test" for edge in res.graph_data.get("edges", [])))
        self.assertTrue(all(link.run_id == "run-test" for link in res.evidence_package.study_compounds))
        aspirin_links = [link for link in res.evidence_package.study_compounds if link.compound_name.casefold() == "aspirin"]
        self.assertTrue(aspirin_links)
        self.assertTrue(all(link.molecular_formula == "C9H8O4" for link in aspirin_links))
        self.assertTrue(all(link.molecular_weight == 180.16 for link in aspirin_links))
        self.assertEqual(lookup.call_count, 1, "A resolved query compound is reused for related-study mapping.")
        self.assertTrue(res.provider_timings)
        self.assertTrue(all(item["execution_mode"] == "SEQUENTIAL" for item in res.provider_timings))
        self.assertIn("pubmed", {item["provider"] for item in res.provider_timings})

    def test_pubmed_timeout_does_not_discard_europe_pmc_records(self):
        mock_lit = MagicMock()
        mock_lit._search_pubmed.side_effect = requests.Timeout()
        mock_lit._search_europe_pmc.return_value = [LiteratureRecord(
            provider="Europe PMC", title="Aspirin cyclooxygenase study", authors=[], year="2024",
            journal="Example", doi="", pmid="123", pmcid="PMC123",
            abstract="Aspirin inhibited cyclooxygenase in an experimental model.",
            source_url="https://europepmc.org/article/MED/123", open_access=None, license=None,
        )]
        agent = KnowledgeAgent(literature_agent=mock_lit, top_k=5)
        fake_pubchem = {"found": False, "status": "NOT_FOUND", "compound_name": "aspirin"}
        fake_dailymed = {"label_status": "EMPTY_RESULTS", "drug_name": "aspirin"}

        with patch("agents.knowledge_agent.lookup_compound", return_value=fake_pubchem), \
             patch("agents.knowledge_agent.get_drug_label", return_value=fake_dailymed):
            result = agent.retrieve("What is the mechanism of aspirin?", "aspirin", workflow=WORKFLOW_B)

        self.assertEqual(result.source_status["pubmed"], "TIMEOUT")
        self.assertEqual(result.source_status["europepmc"], "AVAILABLE")
        self.assertTrue(any(record.provider == "europepmc" for record in result.source_records))
        self.assertEqual(result.adapter_errors["pubmed"], "Timeout")

    def test_kg_fallback_triggered_when_direct_evidence_absent(self):
        mock_lit = MagicMock()
        mock_lit._search_pubmed.return_value = []
        mock_lit._search_europe_pmc.return_value = []
        fake_pubchem = {"found": True, "compound_name": "aspirin", "cid": 2244, "pubchem_url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244", "safety_notes": ["Oral LD50 200 mg/kg in rats."]}
        fake_dailymed = {"label_status": "UNAVAILABLE", "drug_name": "aspirin", "message": "No SPL"}

        ka = KnowledgeAgent(literature_agent=mock_lit, top_k=8)
        with patch("agents.knowledge_agent.lookup_compound", return_value=fake_pubchem), \
             patch("agents.knowledge_agent.get_drug_label", return_value=fake_dailymed):
            res = ka.retrieve("Compare aspirin and triflusal anti-inflammatory activity", workflow="B")

        self.assertTrue(res.evidence_package.coverage.graph_fallback_triggered)
        self.assertGreaterEqual(len(res.evidence_package.graph_paths), 1)
        self.assertGreaterEqual(len(res.evidence_package.toxicity_contexts), 1)

    def test_fluorinated_derivative_paper_is_related_not_direct_fluoro_aspirin_evidence(self):
        body = (
            "Trifluoromethylated beta-lactam derivatives were tested in human leukemic U937 macrophages. "
            "The study measured prostaglandin E2 and thromboxane A2 production. Aspirin was a comparator."
        )
        _, model, _ = KnowledgeAgent._classify_stance_and_model(body, "pubmed")
        self.assertEqual(model, "human U937 cell line")
        self.assertNotEqual(model, "rat")
        paper = SourceRecord(
            record_id="pmid:30734682", provider="pubmed", source_url="https://pubmed.ncbi.nlm.nih.gov/30734682/",
            title="The Effects of Trifluoromethylated Derivatives on Prostaglandin E2 and Thromboxane A2 Production",
            content=body, compound_name="aspirin", experimental_model=model,
            metadata={"abstract_available": True},
        )
        category = KnowledgeAgent._classify_relevance_category(
            paper, ["aspirin"], ["anti-inflammatory activity"], "fluorine",
        )
        self.assertEqual(category, "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE")

    def test_model_terms_use_word_boundaries(self):
        _, model, _ = KnowledgeAgent._classify_stance_and_model(
            "The substrates were demonstrated to inhibit the target.", "pubmed",
        )
        self.assertEqual(model, "")

    def test_parentless_fluorination_uses_modification_and_endpoint_query_without_identity_lookup(self):
        question = (
            "Introducing fluorine into a molecule can improve metabolic stability, "
            "binding affinity or pharmacokinetic properties."
        )
        router = route_query(question)
        mock_lit = MagicMock()
        mock_lit._search_pubmed.return_value = []
        mock_lit._search_europe_pmc.return_value = []
        agent = KnowledgeAgent(literature_agent=mock_lit)

        with patch("agents.knowledge_agent.lookup_compound") as pubchem, \
             patch("agents.knowledge_agent.get_drug_label") as dailymed:
            result = agent.retrieve(question, router_result=router, workflow=WORKFLOW_B)

        pubchem.assert_not_called()
        dailymed.assert_not_called()
        queries = [call.args[0] for call in mock_lit._search_pubmed.call_args_list]
        self.assertTrue(queries)
        self.assertTrue(any("fluorination" in query and "metabolic stability" in query for query in queries))
        self.assertTrue(any("binding affinity" in query for query in queries))
        self.assertTrue(any("pharmacokinetic" in query for query in queries))
        self.assertTrue(any(query.endswith('AND "pharmacokinetic properties"') for query in queries))
        self.assertFalse(result.compound_data.get("cid"))

    def test_silylborane_bench_stability_is_irrelevant_to_parentless_fluorination(self):
        source = SourceRecord(
            record_id="pmid:silylborane", provider="pubmed", source_url="https://example.test/paper",
            title="Introducing Steric Bulk Into Silylboranes: Enhanced Bench Stability",
            content="Silylboranes are intermediates in organic synthesis; steric bulk improves bench stability.",
            compound_name="", experimental_model="",
        )
        category = KnowledgeAgent._classify_relevance_category(
            source, [], ["metabolic stability", "binding affinity", "pharmacokinetic properties"], "fluorine",
        )
        self.assertEqual(category, "IRRELEVANT_EVIDENCE")

    def test_failed_study_identity_lookup_is_not_repeated_for_each_record(self):
        question = "Introducing fluorine into a molecule may improve metabolic stability."
        router = route_query(question)
        study_records = [
            LiteratureRecord(
                provider="PubMed", title=f"Fluorinated aspirin analogue study {pmid}",
                authors=[], year="2024", journal="Example", doi="", pmid=pmid, pmcid="",
                abstract=f"Study {pmid} tested fluorinated aspirin analogs in mice and reported improved metabolic stability.",
                source_url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", open_access=None, license=None,
            )
            for pmid in ("101", "102")
        ]
        mock_lit = MagicMock()
        mock_lit._search_pubmed.return_value = study_records
        mock_lit._search_europe_pmc.return_value = []
        agent = KnowledgeAgent(literature_agent=mock_lit, top_k=5)

        with patch("agents.knowledge_agent.lookup_compound", return_value={
            "found": False, "status": "NOT_FOUND", "compound_name": "aspirin",
        }) as lookup, patch("agents.knowledge_agent.get_drug_label") as dailymed:
            result = agent.retrieve(question, router_result=router, workflow=WORKFLOW_B)

        self.assertEqual(len(result.evidence_package.direct_studies), 2)
        self.assertEqual([call.args[0] for call in lookup.call_args_list], ["aspirin"])
        dailymed.assert_not_called()

    def test_fluorinated_derivative_paper_is_related_not_direct_fluoro_aspirin_evidence(self):
        body = (
            "Trifluoromethylated beta-lactam derivatives were tested in human leukemic U937 macrophages. "
            "The study measured prostaglandin E2 and thromboxane A2 production. Aspirin was a comparator."
        )
        _, model, _ = KnowledgeAgent._classify_stance_and_model(body, "pubmed")
        self.assertEqual(model, "human U937 cell line")
        self.assertNotEqual(model, "rat")
        paper = SourceRecord(
            record_id="pmid:30734682", provider="pubmed", source_url="https://pubmed.ncbi.nlm.nih.gov/30734682/",
            title="The Effects of Trifluoromethylated Derivatives on Prostaglandin E2 and Thromboxane A2 Production",
            content=body, compound_name="aspirin", experimental_model=model,
            metadata={"abstract_available": True},
        )
        category = KnowledgeAgent._classify_relevance_category(
            paper, ["aspirin"], ["anti-inflammatory activity"], "fluorine",
        )
        self.assertEqual(category, "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE")

    def test_model_terms_use_word_boundaries(self):
        _, model, _ = KnowledgeAgent._classify_stance_and_model(
            "The substrates were demonstrated to inhibit the target.", "pubmed",
        )
        self.assertEqual(model, "")


if __name__ == "__main__":
    unittest.main()
