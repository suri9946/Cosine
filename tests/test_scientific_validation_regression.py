"""Mandatory regression tests for COSIN v3.0 scientific validation fixes."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agents.agent0_router import route_query
from agents.chemistry_pharmacology_agent import ChemistryPharmacologyAgent
from agents.judge_agent import JudgeAgent
from agents.knowledge_agent import KnowledgeAgent
from agents.literature_verification_agent import LiteratureRecord, LiteratureVerificationAgent
from agents.orchestrator import ResearchOrchestrator


class ScientificValidationRegressionTests(unittest.TestCase):
    HYP = "Adding a fluorine group to aspirin improves anti-inflammatory activity."
    AUDIT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "scientific_validation_test"

    @classmethod
    def setUpClass(cls):
        cls.AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    def setUp(self):
        for path in self.AUDIT_DIR.glob("*.json"):
            path.unlink()

    def tearDown(self):
        for path in self.AUDIT_DIR.glob("*.json"):
            path.unlink()

    @staticmethod
    def _judge_payload(outcome, relation, evidence_ids=("e1",)):
        return {
            "claims": [{
                "claim_id": "a2-1", "scientific_outcome": outcome,
                "rationale": "Compared with the cited source findings.",
                "evidence_ids": list(evidence_ids),
                "evidence_relations": [{
                    "evidence_id": evidence_id, "relation": relation,
                    "rationale": "The cited source reports this result.",
                } for evidence_id in evidence_ids],
            }],
            "rs_components": [{
                "component_id": component, "value": 4, "evidence_ids": ["e1"],
                "rationale": "Relevant source assessment.", "assessment_status": "ASSESSED",
            } for component in (
                "objective_endpoint", "compound_identity", "modification_combination", "target_pathway",
                "model_species_conditions", "measured_outcome", "claim_finding_correspondence",
            )],
            "scientific_audit": [{
                "audit_item": item, "expected": "Requested scientific detail", "observed": "Source detail",
                "evidence_ids": [] if item == "modification_or_combination" else ["e1"],
                "rationale": "Outside scope." if item == "modification_or_combination" else "Checked against cited source.",
                "status": "NOT_APPLICABLE" if item == "modification_or_combination" else "PASS",
            } for item in (
                "compound_identity", "modification_or_combination", "experimental_endpoint",
                "experimental_model_species", "study_type", "measured_outcomes", "conclusion_scope",
            )],
            "answer": "Reviewed claim.",
        }

    def test_01_irrelevant_search_results_never_satisfy_direct_coverage(self):
        mock_lit = MagicMock()
        mock_lit._search_pubmed.return_value = [
            LiteratureRecord(
                provider="PubMed",
                title="Anti-Inflammatory and Analgesic Activity of Methanolic Root Extract of Verbascum sinaiticum Benth.",
                authors=["A Author"],
                year="2024",
                journal="J Inflamm Res",
                doi="",
                pmid="111",
                pmcid="",
                abstract="Verbascum sinaiticum extract showed anti-inflammatory activity compared to aspirin positive control in mice.",
                source_url="https://pubmed.ncbi.nlm.nih.gov/111/",
                open_access=True,
                license=None,
            )
        ]
        mock_lit._search_europe_pmc.return_value = []
        fake_pc = {"found": True, "compound_name": "aspirin", "cid": 2244, "pubchem_url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244"}
        fake_dm = {"label_status": "UNAVAILABLE", "drug_name": "aspirin"}

        router = route_query(self.HYP)
        ka = KnowledgeAgent(literature_agent=mock_lit, top_k=8)
        with patch("agents.knowledge_agent.lookup_compound", return_value=fake_pc), \
             patch("agents.knowledge_agent.get_drug_label", return_value=fake_dm):
            res = ka.retrieve(self.HYP, router_result=router, workflow="B")

        self.assertFalse(res.evidence_package.coverage.direct_evidence_found)
        self.assertNotEqual(res.evidence_package.coverage.sufficiency_status, "SUFFICIENT")
        self.assertTrue(res.evidence_package.coverage.graph_fallback_triggered)

    def test_02_no_direct_evidence_triggers_kg_fallback(self):
        mock_lit = MagicMock()
        mock_lit._search_pubmed.return_value = []
        mock_lit._search_europe_pmc.return_value = []
        fake_pc = {"found": True, "compound_name": "aspirin", "cid": 2244, "pubchem_url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244"}
        fake_dm = {"label_status": "UNAVAILABLE", "drug_name": "aspirin"}

        router = route_query(self.HYP)
        ka = KnowledgeAgent(literature_agent=mock_lit, top_k=8)
        with patch("agents.knowledge_agent.lookup_compound", return_value=fake_pc), \
             patch("agents.knowledge_agent.get_drug_label", return_value=fake_dm):
            res = ka.retrieve(self.HYP, router_result=router, workflow="B")

        self.assertFalse(res.evidence_package.coverage.direct_evidence_found)
        self.assertTrue(res.evidence_package.coverage.graph_fallback_triggered)
        self.assertGreaterEqual(len(res.evidence_package.graph_paths), 1)

    def test_03_indirect_graph_evidence_discovers_triflusal_and_cox_paths(self):
        mock_lit = MagicMock()
        mock_lit._search_pubmed.return_value = []
        mock_lit._search_europe_pmc.return_value = []
        fake_pc = {"found": True, "compound_name": "aspirin", "cid": 2244, "pubchem_url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244"}
        fake_dm = {"label_status": "UNAVAILABLE", "drug_name": "aspirin"}

        router = route_query(self.HYP)
        ka = KnowledgeAgent(literature_agent=mock_lit, top_k=8)
        with patch("agents.knowledge_agent.lookup_compound", return_value=fake_pc), \
             patch("agents.knowledge_agent.get_drug_label", return_value=fake_dm):
            res = ka.retrieve(self.HYP, router_result=router, workflow="B")

        flat_paths = " ".join(" ".join(p) for p in res.evidence_package.graph_paths).lower()
        self.assertTrue("triflusal" in flat_paths or "cox-1" in flat_paths or "cox-2" in flat_paths)

    def test_04_agent2_rejects_unrelated_source_records_and_offtopic_claims(self):
        client = MagicMock()
        agent2 = ChemistryPharmacologyAgent(client=client)
        # Case A: tagged IRRELEVANT_EVIDENCE / COMPOUND_MENTION_ONLY -> skips model, 0 claims
        res = agent2.interpret(
            self.HYP,
            [{"evidence_id": "e1", "text": "Verbascum sinaiticum root extract in mice.", "relevance_category": "COMPOUND_MENTION_ONLY"}],
            compound_name="aspirin",
        )
        self.assertEqual(res.status, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(res.claims, [])
        client.chat.assert_not_called()

        # Case B: model returns off-topic claim anyway -> rejected by alignment filter
        client.chat.return_value = SimpleNamespace(
            model="ChemLLM",
            raw={"done": True},
            content=json.dumps({
                "claims": [{
                    "text": "Verbascum sinaiticum root extract contains verbascoside flavonoids.",
                    "claim_type": "finding",
                    "evidence_refs": ["E1"],
                    "uncertainty": "low",
                    "requires_verification": True,
                }]
            }),
        )
        res2 = agent2.interpret(
            self.HYP,
            [{"evidence_id": "e1", "text": "Verbascum sinaiticum root extract contains verbascoside.", "relevance_category": "INDIRECT_MECHANISTIC_EVIDENCE"}],
            compound_name="aspirin",
        )
        self.assertEqual(res2.status, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(res2.claims, [])

    def test_05_agent3_marks_off_topic_claim_irrelevant_without_claim_searches(self):
        session = MagicMock()
        session.headers = {}
        agent3 = LiteratureVerificationAgent(session=session, min_interval=0)
        agent3._search_pubmed = MagicMock(return_value=[])
        agent3._search_europe_pmc = MagicMock(return_value=[])
        res = agent3.verify(
            [{"claim_id": "a2-1", "text": "Verbascum sinaiticum methanolic root extract inhibits iNOS."}],
            compound_name="aspirin",
            original_hypothesis=self.HYP,
            max_attempts=1,
        )
        self.assertEqual(res.claims[0].status, "IRRELEVANT")
        self.assertEqual(res.claim_searches[0].path_type if hasattr(res.claim_searches[0], "path_type") else "CLAIM", "CLAIM")
        self.assertEqual(res.claims[0].attempt_count, 0)
        self.assertEqual(res.claims[0].evidence_ids, [])
        self.assertEqual(agent3._search_pubmed.call_count, 2)  # original hypothesis + global counter-evidence
        self.assertEqual(agent3._search_europe_pmc.call_count, 2)

    def test_06_agent4_forbids_not_evaluable_with_approved(self):
        client = MagicMock()
        client.chat.return_value = SimpleNamespace(
            model="llama3.2:3b",
            raw={"done": True},
            content=json.dumps({
                **self._judge_payload("NOT_EVALUABLE", "UNRELATED"),
            }),
        )
        judge = JudgeAgent(client=client)
        interp = SimpleNamespace(status="COMPLETED", claims=[{"claim_id": "a2-1", "text": "Fluorinated aspirin inhibits COX-2.", "claim_type": "finding", "evidence_ids": ["e1"]}])
        verif = SimpleNamespace(status="COMPLETED", claims=[SimpleNamespace(claim_id="a2-1", status="RECORDS_FOUND", records=[{"title": "Study"}], provider_errors={})])
        res = judge.evaluate(self.HYP, [{"evidence_id": "e1", "provider": "PubMed", "text": "Experimental study tested a fluorinated aspirin compound."}], interp, verif, compound_name="aspirin", requested_endpoints=["anti-inflammatory activity"])
        self.assertNotEqual(res.claims[0].decision, "APPROVED")
        self.assertEqual(res.status, "NEEDS_MORE_EVIDENCE")

    def test_07_genuine_direct_evidence_hypothesis_succeeds(self):
        mock_lit = MagicMock()
        mock_lit._search_pubmed.return_value = [
            LiteratureRecord(
                provider="PubMed",
                title="Fluorinated aspirin derivative enhances anti-inflammatory activity in vivo",
                authors=["B Researcher"],
                year="2025",
                journal="Med Chem",
                doi="",
                pmid="222",
                pmcid="",
                abstract="A fluorinated aspirin analog demonstrated improved anti-inflammatory activity via COX-2 inhibition in rats.",
                source_url="https://pubmed.ncbi.nlm.nih.gov/222/",
                open_access=True,
                license=None,
            )
        ]
        mock_lit._search_europe_pmc.return_value = []
        fake_pc = {"found": True, "compound_name": "aspirin", "cid": 2244, "pubchem_url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244"}
        fake_dm = {"label_status": "UNAVAILABLE", "drug_name": "aspirin"}

        router = route_query(self.HYP)
        ka = KnowledgeAgent(literature_agent=mock_lit, top_k=8)
        with patch("agents.knowledge_agent.lookup_compound", return_value=fake_pc), \
             patch("agents.knowledge_agent.get_drug_label", return_value=fake_dm):
            res = ka.retrieve(self.HYP, router_result=router, workflow="B")

        self.assertTrue(res.evidence_package.coverage.direct_evidence_found)
        self.assertEqual(res.evidence_package.coverage.sufficiency_status, "SUFFICIENT")
        self.assertEqual(res.source_records[0].relevance_category, "EXACT_DIRECT_EVIDENCE")

    def test_08_contradictory_evidence_caps_evs_and_blocks_approval(self):
        client = MagicMock()
        payload = self._judge_payload("CONTRADICTED", "RELEVANT_CONTRADICTORY")
        modification_item = next(item for item in payload["scientific_audit"] if item["audit_item"] == "modification_or_combination")
        modification_item.update(status="PASS", evidence_ids=["e1"], rationale="The source identifies the fluorinated compound tested.")
        client.chat.return_value = SimpleNamespace(
            model="llama3.2:3b",
            raw={"done": True},
            content=json.dumps(payload),
        )
        judge = JudgeAgent(client=client)
        interp = SimpleNamespace(status="COMPLETED", claims=[{"claim_id": "a2-1", "text": "Fluorinated aspirin improves anti-inflammatory activity.", "claim_type": "finding", "evidence_ids": ["e1"]}])
        verif = SimpleNamespace(status="COMPLETED", claims=[SimpleNamespace(claim_id="a2-1", status="RECORDS_FOUND", records=[{"evidence_id": "e3", "title": "Negative trial"}], provider_errors={})])
        res = judge.evaluate(self.HYP, [{"evidence_id": "e1", "provider": "PubMed", "text": "Original clinical study tested fluorinated aspirin and found no anti-inflammatory improvement."}], interp, verif, compound_name="aspirin")
        self.assertEqual(res.status, "NEEDS_REVISION")
        self.assertEqual(res.claims[0].scientific_outcome, "CONTRADICTED")

    def test_09_unspecified_modification_position_marks_structure_unresolved(self):
        res = route_query(self.HYP)
        self.assertEqual(res.parent_compound, "aspirin")
        self.assertEqual(res.proposed_modification, "fluorination")
        self.assertEqual(res.modification_position, "unspecified")
        self.assertEqual(res.comparator, "aspirin")
        self.assertEqual(res.structure_resolution_status, "unresolved_underspecified")

    def test_10_consecutive_runs_have_zero_cross_run_contamination(self):
        orch = ResearchOrchestrator(audit_dir=self.AUDIT_DIR)
        fake_pc_1 = {"found": True, "compound_name": "aspirin", "cid": 2244, "molecular_formula": "C9H8O4", "molecular_weight": 180.16, "canonical_smiles": "CC(=O)OC1=CC=CC=C1C(=O)O", "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"}
        fake_pc_2 = {"found": True, "compound_name": "metformin", "cid": 4091, "molecular_formula": "C4H11N5", "molecular_weight": 129.16, "canonical_smiles": "CN(C)C(=N)NC(=N)N", "inchikey": "XZWYZCKEXWPOFF-UHFFFAOYSA-N"}
        fake_dm = {"label_status": "UNAVAILABLE", "drug_name": "test"}

        with patch("agents.knowledge_agent.lookup_compound", side_effect=[fake_pc_1, fake_pc_2]), \
             patch("agents.knowledge_agent.get_drug_label", return_value=fake_dm):
            r1 = orch.run("What is aspirin?")
            r2 = orch.run("What is metformin?")

        self.assertEqual(r1.compound_name, "aspirin")
        self.assertEqual(r2.compound_name, "metformin")
        self.assertNotIn("aspirin", r2.answer.lower())
        self.assertNotEqual(r1.request_id, r2.request_id)


if __name__ == "__main__":
    unittest.main()
