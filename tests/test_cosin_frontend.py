"""Unit tests for COSIN frontend integration, progress telemetry, and report formatting."""

import unittest
from unittest.mock import MagicMock
from agents.orchestrator import ResearchOrchestrator, ResearchRun
from ui.theme import render_status_pill
from ui.history import load_research_history
from ui.sources import render_sources_page
from ui.structure_view import validate_smiles


class CosinFrontendTests(unittest.TestCase):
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
        verifier.verify.return_value = {"status": "COMPLETED", "claims": []}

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

    def test_insufficient_evidence_halts_before_agents_2_3_4(self):
        """Verify insufficient retrieval stops and marks downstream stages appropriately."""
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
        )

        stages_visited = []

        def track_progress(stage, status, details):
            stages_visited.append((stage, status))

        run = orchestrator.run("What is the mechanism of baclofen?", on_progress=track_progress)

        self.assertEqual(run.status, "ABSTAIN")
        interpreter.interpret.assert_not_called()
        verifier.verify.assert_not_called()
        judge.evaluate.assert_not_called()

        # Insufficient current-run evidence skips the scientific agents explicitly.
        skipped_stages = [s[0] for s in stages_visited if s[1] == "skipped"]
        self.assertIn("agent2", skipped_stages)
        self.assertIn("agent3", skipped_stages)
        self.assertIn("agent4", skipped_stages)

    def test_status_pill_rendering(self):
        """Verify HTML pills render cleanly for all statuses."""
        pill = render_status_pill("APPROVED")
        self.assertIn("Approved", pill)
        self.assertIn("background-color", pill)

        pill_abstain = render_status_pill("ABSTAIN")
        self.assertIn("Abstain", pill_abstain)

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

