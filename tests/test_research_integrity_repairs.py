"""Offline integrity and timeout regressions. No scientific outcomes are scored."""
import json
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agents.agent1_coverage import QueryContext, classify_record, mechanism_sentences
from agents.agent1_research_agent import _action_schema
from agents.agent1_tools import PubMedSearchArgs, PubChemIdentityArgs
from agents.chemistry_pharmacology_agent import ChemistryPharmacologyAgent
from agents.literature_verification_agent import LiteratureVerificationAgent, _publication_keys
from agents.orchestrator import _format_workflow_a_answer
from agents.retrieval.source_record import make_source_record
from agents.build_final_submission import calculate_operational_metrics
from ui.execution import run_interactive
from ui.theme import render_status_pill


QUESTION = "What is the mechanism of action of ExampleDrug?"
MECHANISM = "ExampleDrug inhibits the activity of the target enzyme in the reported assay."
PASSAGE = {"evidence_id": "e1", "source_title": "ExampleDrug.", "provider": "pubchem",
           "text": MECHANISM, "relevance_category": "INDIRECT_MECHANISTIC_EVIDENCE", "stance": "neutral"}


def draft(text, refs, kind="finding"):
    return {"text": text, "claim_type": kind, "evidence_refs": refs, "requires_verification": True,
            "uncertainty": "Limited to the passage."}


def interpret(claim, evidence, question=QUESTION):
    client = Mock()
    content = json.dumps({"summary": "Unsupported extra conclusion [E1].", "claims": [claim]})
    client.chat.return_value = SimpleNamespace(model="test", raw={"done": True}, content=content)
    return ChemistryPharmacologyAgent(client).interpret(question, evidence, compound_name="ExampleDrug"), client


class ResearchIntegrityRepairs(unittest.TestCase):
    def test_action_contract_requires_tool_specific_inputs(self):
        schema = _action_schema({"pubmed_search": SimpleNamespace(args_model=PubMedSearchArgs),
                                 "pubchem_identity_lookup": SimpleNamespace(args_model=PubChemIdentityArgs)})
        required = {s["properties"]["tool"]["enum"][0]: s["properties"]["arguments"]["required"]
                    for s in schema["oneOf"] if "tool" in s["properties"]}
        self.assertIn("query", required["pubmed_search"])
        self.assertIn("compound", required["pubchem_identity_lookup"])

    def test_clinical_objective_cannot_satisfy_mechanism_retrieval(self):
        record = make_source_record(provider="pubmed", title="ExampleDrug.",
                                    source_url="https://example.test", compound_name="ExampleDrug",
                                    content="PURPOSE: ExampleDrug inhibits the target enzyme. METHODS: A trial.",
                                    experimental_model="human")
        context = QueryContext(question=QUESTION, compounds=("ExampleDrug",))
        self.assertEqual(classify_record(record, context), "COMPOUND_MENTION_ONLY")

    def test_mechanism_requires_a_complete_statement(self):
        self.assertEqual(mechanism_sentences(MECHANISM[:-1], ["ExampleDrug"]), [])
        self.assertEqual(mechanism_sentences("METHODS: " + MECHANISM, ["ExampleDrug"]), [])
        self.assertEqual(mechanism_sentences("RESULTS: " + MECHANISM, ["ExampleDrug"]), [MECHANISM])

    def test_one_word_title_and_literature_do_not_hide_relevant_pharmacology(self):
        clinical = {**PASSAGE, "provider": "pubmed", "evidence_id": "e2",
                    "text": "OBJECTIVE: Compare ExampleDrug with a control."}
        result, client = interpret(draft(MECHANISM, ["E1"], "interpretation"), [clinical, PASSAGE])
        self.assertEqual(client.chat.call_count, 1)
        self.assertEqual(result.claims[0]["evidence_ids"], ["e1"])
        self.assertEqual(result.claims[0]["supporting_evidence_ids"], [])
        self.assertEqual(result.structured_summary["observed_results"], [])
        self.assertEqual(result.structured_summary["summary_citations"], [{"ref": "E1", "evidence_id": "e1"}])
        self.assertIn(MECHANISM, result.answer)
        self.assertNotIn("Unsupported extra", result.answer)
        self.assertIn("Indirect", result.answer)

    def test_unrelated_draft_cannot_borrow_valid_source_id(self):
        claim = draft("ExampleDrug activates a different enzyme in patients.", ["E1"], "interpretation")
        result, client = interpret(claim, [PASSAGE])
        self.assertEqual(client.chat.call_count, 2)
        self.assertEqual(result.claims, [])
        self.assertEqual(result.status, "INSUFFICIENT_EVIDENCE")

    def test_objectives_do_not_become_observed_outcomes(self):
        text = "OBJECTIVE: Compare ExampleDrug with a control in the treatment study."
        result, _ = interpret(draft(text, ["E1"]), [{**PASSAGE, "text": text}], "What did ExampleDrug change?")
        self.assertEqual(result.claims, [])

    def test_an_unrelated_second_citation_cannot_hide_behind_the_first(self):
        unrelated = {**PASSAGE, "evidence_id": "e2", "text": "ExampleDrug appears on a product label."}
        result, _ = interpret(draft(MECHANISM, ["E1", "E2"]), [PASSAGE, unrelated],
                              "What was reported about ExampleDrug?")
        # The model's own multi-citation claim is still rejected. What may remain is the evidence-only
        # fallback, which quotes a single record verbatim and cites just that record, so an unrelated
        # source can never be carried along by a related one.
        self.assertTrue(all(claim.get("generation_mode") == "EXTRACTIVE_FROM_AGENT1_EVIDENCE"
                            for claim in result.claims))
        for claim in result.claims:
            self.assertEqual(claim["evidence_ids"], ["e1"])
            self.assertNotIn("e2", claim["evidence_ids"])
            self.assertIn(claim["text"], PASSAGE["text"])

    def test_unrelated_significance_and_negatives_are_not_source_relations(self):
        label = LiteratureVerificationAgent._classify_record_stance
        self.assertEqual(label({"abstract": "No significant difference in a different test."}, MECHANISM), "neutral")
        self.assertEqual(label({"abstract": "Another outcome significantly improved."}, MECHANISM), "neutral")
        self.assertEqual(label({"abstract": MECHANISM}, MECHANISM), "supporting")

    def test_same_paper_is_recognized_across_provider_id_formats(self):
        first = _publication_keys({"pmc_id": "PMC123", "doi": "10.123/TEST"})
        self.assertEqual(first, _publication_keys({"pmcid": "pmc123", "doi": "https://doi.org/10.123/test"}))

    def test_formula_question_does_not_substitute_a_product_label(self):
        text = _format_workflow_a_answer("ExampleDrug", {"found": False},
                                         {"label_status": "AVAILABLE", "title": "Unrelated kit"},
                                         "What is the molecular formula of ExampleDrug?")
        self.assertIn("unavailable", text)
        self.assertNotIn("kit", text)

    def test_comparison_does_not_enter_formula_denominator(self):
        common = dict(final_status="ABSTAIN", technical_failure=None, degraded_execution=None, timeout=None,
                      agent1_fallback=None, answer="", abstained=True, total_seconds=None, evidence_records=0,
                      traceable_records=0)
        rows = [{**common, "case_id": key, "formula_source_record_agreement": value}
                for key, value in [("Q001", True), ("Q001", None), ("Q003", False)]]
        metrics = {m["metric"]: m for m in calculate_operational_metrics(rows)}
        self.assertEqual(metrics["Q001_source_record_agreement"]["denominator"], 1)

    def test_timeout_and_revision_are_terminal_labels(self):
        self.assertIn("Timed Out", render_status_pill("TIMEOUT"))
        self.assertIn("Needs Revision", render_status_pill("NEEDS_REVISION"))

    def test_diagnostics_do_not_probe_on_page_load(self):
        from ui import system_status
        with patch.object(system_status, "st") as page, patch.object(system_status.requests, "get") as get:
            page.button.return_value = False
            page.session_state = {}
            system_status.render_system_status_page()
            get.assert_not_called()

    def test_similarly_named_tags_are_not_installed_configured_models(self):
        from ui import system_status
        with patch.object(system_status.requests, "get") as get:
            get.return_value.status_code = 200
            get.return_value.json.return_value = {"models": [{"name": system_status.CHEM_MODEL + "-other"},
                                                            {"name": system_status.JUDGE_MODEL}]}
            result = system_status.check_ollama_and_models()
        self.assertEqual(result["chem_model"], "FAILED")
        self.assertEqual(result["judge_model"], "COMPLETED")


class InteractiveDeadline(unittest.TestCase):
    def setUp(self):
        self.folder = Path(__file__).resolve().parents[1] / "reports" / "test_artifacts" / uuid.uuid4().hex
        self.folder.mkdir(parents=True)

    def tearDown(self):
        for artifact in self.folder.glob("*.json"):
            artifact.unlink()
        self.folder.rmdir()

    def test_stalled_retrieval_is_bounded_and_saved_as_technical_failure(self):
        import io
        import threading
        stopped = threading.Event()
        def read_events(stream, events):
            events.put({"stage": "agent1", "status": "running", "details": {}})
            stopped.wait(2)
        worker = Mock(stdin=io.BytesIO(), stdout=io.BytesIO())
        worker.poll.return_value = None
        worker.terminate.side_effect = stopped.set
        with patch("ui.execution.subprocess.Popen", return_value=worker), \
             patch("ui.execution._read_events", side_effect=read_events), \
             patch.dict("os.environ", {"COSIN_AGENT1_MAX_SECONDS": "0.1"}):
            result = run_interactive("offline deadline check", Mock(), Mock(), audit_dir=self.folder, total_seconds=3)
        self.assertEqual(result["stage_errors"], {"agent1": "DeadlineExceeded"})
        self.assertTrue(result["technical_execution_failure"])
        self.assertFalse(result["actual_answer_approved"])
        self.assertFalse(result["abstained"])
        self.assertEqual(result["scientific_verdict"], "NOT_EVALUABLE")
        self.assertEqual(json.loads(Path(result["audit_path"]).read_text())["status"], "TIMEOUT")
        worker.terminate.assert_called_once()

    def test_actual_worker_returns_empty_input_error_without_network_or_inference(self):
        result = run_interactive("", Mock(), Mock(), audit_dir=self.folder, total_seconds=30)
        self.assertEqual(result["stage_errors"], {"intake": "question is empty"})
        self.assertFalse(result["actual_answer_approved"])
