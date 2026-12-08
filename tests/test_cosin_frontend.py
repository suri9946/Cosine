"""Unit tests for COSIN frontend integration, progress telemetry, and report formatting."""

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from agents.orchestrator import ResearchOrchestrator, ResearchRun
from ui.theme import render_status_pill
from ui.tracker import _render_stage_subdetails
from ui.report import _render_experimental_comparisons, _render_toxicity_table
from ui.history import load_research_history
from ui.sources import render_sources_page
from ui.structure_view import validate_smiles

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
            "Original hypothesis and counter-evidence searches completed. Per-claim verification was skipped "
            "because Agent 2 did not produce a valid summary or claims.",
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


if __name__ == "__main__":
    unittest.main()

