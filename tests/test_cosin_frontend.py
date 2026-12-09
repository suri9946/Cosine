"""Unit tests for COSIN frontend integration, progress telemetry, and report formatting."""

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from agents.orchestrator import ResearchOrchestrator, ResearchRun
from ui.theme import render_status_pill
from ui.tracker import _render_stage_subdetails
from ui.report import (
    _classify_hypothesis_relevance, _render_experimental_comparisons,
    _render_hypothesis_relevance, _render_related_study_structures, _render_toxicity_table,
)
from ui.history import load_research_history
from ui.sources import render_sources_page
from ui.structure_view import render_compound_card, validate_smiles

AUDIT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "frontend_test"


class CosinFrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    def setUp(self):
        for path in AUDIT_DIR.glob("*.json"):
            path.unlink()

    def tearDown(self):
        for path in AUDIT_DIR.glob("*.json"):
            path.unlink()

    def test_progress_callback_emits_ordered_stages(self):
        """Verify on_progress callback receives notifications for stages."""
        retriever = MagicMock()
        retriever.search.return_value = [{"evidence_id": "ev1", "source": "test.pdf"}]
        retriever.assess_evidence.return_value = {
            "status": "RETRIEVAL_RELEVANT_REVIEW_REQUIRED",
            "topic": "mechanism",
        }

        interpreter = MagicMock()
        interpreter.interpret.return_value = MagicMock(
            status="COMPLETED",
            claims=[MagicMock(claim_id="c1", text="Paracetamol inhibits COX", evidence_ids=["ev1"])],
        )

        verifier = MagicMock()
        verifier.verify.return_value = {"status": "COMPLETED", "claims": [
            {"claim_id": "c1", "status": "RECORDS_FOUND", "records": [], "provider_errors": {}}
        ]}

        judge = MagicMock()
        judge.evaluate.return_value = MagicMock(
            status="APPROVED",
            answer="Paracetamol inhibits COX.",
            claims=[],
            reasons=[],
        )

        orchestrator = ResearchOrchestrator(
            retriever=retriever,
            interpreter=interpreter,
            verifier=verifier,
            judge=judge,
            audit_dir=AUDIT_DIR,
        )

        stages_visited = []

        def track_progress(stage, status, details):
            stages_visited.append((stage, status))

        run = orchestrator.run("How does paracetamol work?", on_progress=track_progress)

        self.assertEqual(run.status, "APPROVED")
        # Ensure agent1, agent2, agent3, agent4 were all notified
        stage_names = [s[0] for s in stages_visited]
        self.assertIn("agent1", stage_names)
        self.assertIn("agent2", stage_names)
        self.assertIn("agent3", stage_names)
        self.assertIn("agent4", stage_names)

    def test_insufficient_evidence_still_runs_agent3_but_skips_agent4(self):
        """Verify Agent 3 hypothesis/counter searches proceed without Agent 2 evidence."""
        retriever = MagicMock()
        retriever.search.return_value = []
        retriever.assess_evidence.return_value = {
            "status": "RETRIEVAL_INSUFFICIENT_EVIDENCE",
            "topic": "unknown",
        }

        interpreter = MagicMock()
        verifier = MagicMock()
        judge = MagicMock()

        orchestrator = ResearchOrchestrator(
            retriever=retriever,
            interpreter=interpreter,
            verifier=verifier,
            judge=judge,
            audit_dir=AUDIT_DIR,
        )

        stages_visited = []

        def track_progress(stage, status, details):
            stages_visited.append((stage, status))

        run = orchestrator.run("What is the mechanism of baclofen?", on_progress=track_progress)

        self.assertEqual(run.status, "ABSTAIN")
        interpreter.interpret.assert_called_once()
        self.assertEqual(run.interpretation.status, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(run.interpretation.claims, [])
        verifier.verify.assert_called_once()
        judge.evaluate.assert_not_called()

        # Agent 2 returns a local evidence-gap report; Agents 3 and 4 still
        # follow their existing independent-search and fail-closed paths.
        skipped_stages = [s[0] for s in stages_visited if s[1] == "skipped"]
        self.assertIn("agent4", skipped_stages)
        self.assertNotIn("agent3", skipped_stages)

    def test_status_pill_rendering(self):
        """Verify HTML pills render cleanly for all statuses."""
        pill = render_status_pill("APPROVED")
        self.assertIn("Approved", pill)
        self.assertIn("background-color", pill)

        pill_abstain = render_status_pill("ABSTAIN")
        self.assertIn("Abstain", pill_abstain)

    def test_failed_stage_surfaces_error_stored_in_details(self):
        with patch("ui.tracker.st.error") as show_error, patch("ui.tracker.st.caption") as show_details:
            _render_stage_subdetails("agent2", "FAILED", {"error": "OllamaUnavailable", "message": "model unavailable"}, None)
        show_error.assert_called_once_with("Stage Exception: OllamaUnavailable")
        show_details.assert_called_once_with("Details: model unavailable")

    def test_agent3_failure_ui_explains_skipped_claim_search(self):
        verification = {
            "claim_path_status": "SKIPPED_AGENT2_FAILURE",
            "claims": [],
            "original_hypothesis_search": {"status": "RECORDS_FOUND", "records": [{"evidence_id": "h1"}]},
            "counter_evidence_searches": [{"status": "NO_RECORDS", "records": []}],
            "claim_searches": [],
        }
        with patch("ui.tracker.st.markdown"), patch("ui.tracker.st.caption") as show_caption:
            _render_stage_subdetails("agent3", "NEEDS_ATTENTION", {"verification": verification}, None)
        self.assertIn(
            "Hypothesis-level retrieval completed. Per-claim verification was skipped because Agent 2 "
            "returned no valid evidence-grounded claims.",
            [call.args[0] for call in show_caption.call_args_list],
        )

    def test_experimental_comparison_section_states_when_no_study_data_exists(self):
        with patch("ui.report.st.caption") as show_caption:
            _render_experimental_comparisons()
        show_caption.assert_called_once_with("No validated study-specific experimental comparison available.")

    def test_hazard_context_table_does_not_present_inferred_study_conditions(self):
        note = {
            "context_type": "REGULATORY_HAZARD", "compound_name": "aspirin",
            "finding": "H302: Harmful if swallowed", "source_id": "PubChem CID 2244",
            "dose": "Not specified", "species": "Not specified",
        }
        with patch("ui.report.st.caption"), patch("ui.report.st.dataframe") as show_table:
            _render_toxicity_table([note])
        columns = show_table.call_args.args[0][0]
        self.assertEqual(columns["Finding"], "H302: Harmful if swallowed")
        self.assertNotIn("Dose", columns)
        self.assertNotIn("Species", columns)

    def test_load_research_history(self):
        """Verify research history loads real audit JSONs."""
        history = load_research_history()
        self.assertIsInstance(history, list)
        if history:
            self.assertIn("request_id", history[0])
            self.assertIn("question", history[0])

    def test_smiles_validation_helper(self):
        """Verify RDKit SMILES validation helper works for valid and invalid inputs."""
        valid, canonical = validate_smiles("CC(=O)OC1=CC=CC=C1C(=O)O")
        self.assertTrue(valid)
        self.assertIsNotNone(canonical)
        invalid, _ = validate_smiles("not-a-valid-smiles-%%%")
        self.assertFalse(invalid)
        self.assertTrue(callable(render_sources_page))

    def test_related_study_card_receives_verified_formula_and_weight(self):
        evidence_package = {
            "related_studies": [{"record_id": "study-1"}],
            "study_compounds": [{
                "evidence_id": "study-1", "compound_name": "aspirin", "role": "mentioned",
                "resolution_status": "resolved", "pubchem_cid": 2244,
                "molecular_formula": "C9H8O4", "molecular_weight": 180.16,
                "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
            }],
        }
        with patch("ui.report.st.markdown"), patch("ui.report.render_compound_card") as render:
            _render_related_study_structures(evidence_package)
        render.assert_called_once()
        related_data = render.call_args.kwargs["compound_data"]
        self.assertEqual(related_data["molecular_formula"], "C9H8O4")
        self.assertEqual(related_data["molecular_weight"], 180.16)
        self.assertEqual(related_data["cid"], 2244)

    def test_structure_card_uses_plain_safe_text_without_rendering_raw_html(self):
        columns = (MagicMock(), MagicMock())
        text_calls = []
        with patch("ui.structure_view.st.columns", return_value=columns), \
             patch("ui.structure_view.st.container") as container, \
             patch("ui.structure_view.st.text", side_effect=lambda value: text_calls.append(str(value))), \
             patch("ui.structure_view.st.info"), patch("ui.structure_view.st.caption"), \
             patch("ui.structure_view.st.markdown") as markdown, \
             patch("ui.structure_view.validate_smiles", return_value=(False, None)):
            container.return_value.__enter__.return_value = MagicMock()
            render_compound_card(
                {"compound_name": "<b>Aspirin</b>"},
                compound_data={
                    "cid": 2244, "molecular_formula": "<strong>C9H8O4</strong>",
                    "molecular_weight": 180.16, "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                },
            )
        markdown.assert_not_called()
        self.assertTrue(any(item == "Molecular Formula: C9H8O4" for item in text_calls))
        self.assertTrue(any(item == "Molecular Weight: 180.16 g/mol" for item in text_calls))
        self.assertTrue(any(item == "Aspirin" for item in text_calls))
        self.assertFalse(any("<" in item or ">" in item for item in text_calls))

    def test_hypothesis_relevance_uses_abstract_content_and_keeps_direct_coverage_separate(self):
        records = [
            {
                "record_id": "fluor", "title": "Trifluoromethylated derivatives",
                "content": "OBJECTIVE: The aim of this study was to examine synthesized organo-fluorine compounds on prostaglandin production.",
                "evidence_tier": "kg_guided", "relevance_category": "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE",
                "experimental_model": "U937 cells",
            },
            {
                "record_id": "aspirin", "title": "Mechanism of nonsteroidal anti-inflammatory drugs",
                "content": "Aspirin was developed as a form of salicylate and inhibits cyclooxygenase.",
                "evidence_tier": "related_work", "relevance_category": "INDIRECT_MECHANISTIC_EVIDENCE",
            },
            {
                "record_id": "cox", "title": "Photoswitchable COX-2 inhibitors",
                "content": "In vitro experiments tested new COX-2 inhibitors.",
                "evidence_tier": "kg_guided", "relevance_category": "INDIRECT_MECHANISTIC_EVIDENCE",
            },
            {"record_id": "other", "title": "A molecular docking workflow", "content": "No relevant target is discussed."},
        ]
        self.assertEqual(
            [_classify_hypothesis_relevance(record) for record in records],
            ["Related fluorination research", "Aspirin background", "Other COX research", "Irrelevant"],
        )
        rows = []
        with patch("ui.report.st.markdown"), \
             patch("ui.report.st.dataframe", side_effect=lambda data, **kwargs: rows.extend(data)), \
             patch("ui.report.st.caption") as show_caption:
            _render_hypothesis_relevance(records, direct_evidence_found=False)
        self.assertEqual(len(rows), 4)
        self.assertFalse(any(row["Relevance to hypothesis"] == "Direct experimental evidence" for row in rows))
        show_caption.assert_called_once_with(
            "Direct hypothesis evidence coverage is tracked independently: not found. "
            "Related literature does not increase this metric."
        )


if __name__ == "__main__":
    unittest.main()

