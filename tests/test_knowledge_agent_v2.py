"""Unit tests for Agent 1 Multi-Source Retrieval Orchestrator."""

import unittest
from unittest.mock import MagicMock, patch

from agents.knowledge_agent import KnowledgeAgent
from agents.literature_verification_agent import LiteratureRecord
from agents.retrieval.source_record import SourceRecord
from agents.retrieval.source_record import SourceRecord


class KnowledgeAgentV2Tests(unittest.TestCase):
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
        with patch("agents.knowledge_agent.lookup_compound", return_value=fake_pubchem), \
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
        self.assertTrue(res.provider_timings)
        self.assertTrue(all(item["execution_mode"] == "SEQUENTIAL" for item in res.provider_timings))
        self.assertIn("pubmed", {item["provider"] for item in res.provider_timings})
        self.assertTrue(res.provider_timings)
        self.assertTrue(all(item["execution_mode"] == "SEQUENTIAL" for item in res.provider_timings))
        self.assertIn("pubmed", {item["provider"] for item in res.provider_timings})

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
