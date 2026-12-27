import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from agents.orchestrator import ResearchOrchestrator, _format_workflow_a_answer
from agents.chemistry_pharmacology_agent import Agent2OutputInvalid, ChemistryPharmacologyAgent
from agents.judge_agent import JudgeAgent
from agents.knowledge_agent import KnowledgeAgent
from agents.ollama_client import JUDGE_MODEL
from agents.retrieval.source_record import EvidencePackage

AUDIT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "orchestrator_test"

EVIDENCE = [{"evidence_id": "ev-1", "provider": "PubMed", "evidence_type": "DIRECT_EVIDENCE_CANDIDATE", "text": "Aspirin experimental study reports a measured cyclooxygenase endpoint."}]
ASSESSMENT = {"status": "RETRIEVAL_RELEVANT_REVIEW_REQUIRED", "direct_candidates": 1}
CLAIM = {"claim_id": "a2-1", "text": "Claim.", "claim_type": "finding", "evidence_ids": ["ev-1"]}


class OrchestratorTests(unittest.TestCase):
    def test_workflow_a_does_not_report_provider_error_as_compound_absence(self):
        error_answer = _format_workflow_a_answer(
            "paracetamol", {"found": False, "status": "ERROR"},
            {"label_status": "ERROR", "message": "DailyMed request failed: ProxyError"},
        )
        not_found_answer = _format_workflow_a_answer(
            "paracetamol", {"found": False, "status": "NOT_FOUND"},
            {"label_status": "EMPTY_RESULTS", "message": "No label matched."},
        )
        self.assertIn("lookup did not complete successfully (ERROR)", error_answer)
        self.assertIn("no absence conclusion can be drawn", error_answer)
        self.assertNotIn("No PubChem compound record was found", error_answer)
        self.assertIn("No PubChem compound record was found", not_found_answer)

    def test_experiment_seed_is_applied_to_all_local_model_clients(self):
        orchestrator = ResearchOrchestrator(random_seed=20261209)
        self.assertEqual(orchestrator.llm.client.seed, 20261209)
        self.assertIs(orchestrator.llm.client, orchestrator.interpreter.client)  # one shared ChemLLM client
        self.assertEqual(orchestrator.interpreter.client.seed, 20261209)
        self.assertEqual(orchestrator.judge.client.seed, 20261209)
        self.assertEqual(orchestrator.experiment_config["random_seed"], 20261209)

    @classmethod
    def setUpClass(cls):
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    def setUp(self):
        for path in AUDIT_DIR.glob("*.json"):
            path.unlink()

    def tearDown(self):
        for path in AUDIT_DIR.glob("*.json"):
            path.unlink()

    def setup_pipeline(self, tmp_path):
        retriever = Mock()
        retriever.search.return_value = EVIDENCE
        retriever.assess_evidence.return_value = ASSESSMENT
        interpreter = Mock()
        interpreter.interpret.return_value = SimpleNamespace(status="COMPLETED", claims=[CLAIM], raw_response={"model": "m"})
        verifier = Mock()
        verifier.verify.return_value = SimpleNamespace(status="COMPLETED", claims=[SimpleNamespace(
            claim_id="a2-1", status="RECORDS_FOUND", records=[], provider_errors={})])
        judge = Mock()
        judge.evaluate.return_value = SimpleNamespace(status="APPROVED", answer="Claim.")
        return ResearchOrchestrator(retriever, interpreter, verifier, judge, audit_dir=tmp_path), retriever, interpreter, verifier, judge

    def test_happy_path_audits_complete_run_and_raw_stages(self):
        orchestrator, _, interpreter, verifier, judge = self.setup_pipeline(AUDIT_DIR)
        result = orchestrator.run("question")
        self.assertEqual(result.status, "APPROVED")
        self.assertEqual(
            set(result.stage_timings_ms),
            {"agent0", "agent0_router", "agent1", "agent2", "agent3", "agent4", "total"},
        )
        self.assertTrue(Path(result.audit_path).is_file())
        payload = json.loads(Path(result.audit_path).read_text(encoding="utf-8"))
        self.assertEqual(payload["question"], "question")
        self.assertEqual(payload["router_result"]["research_query"]["schema_version"], "cosin.research-query.v1")
        self.assertNotIn("research_plan", payload["router_result"])
        self.assertFalse(payload["experiment_config"]["agent0_llm_planning"])
        self.assertEqual(payload["experiment_config"]["agent3_independent_verification"], True)
        self.assertEqual(payload["stage_timings_ms"], result.stage_timings_ms)
        self.assertEqual(payload["interpretation"]["raw_response"], {"model": "m"})
        interpreter.interpret.assert_called_once()
        verifier.verify.assert_called_once()
        judge.evaluate.assert_called_once()
        agent3_input = verifier.verify.call_args.args[0]
        agent4_input = judge.evaluate.call_args.args[0]
        self.assertEqual(agent3_input.original_hypothesis, "question")
        self.assertEqual(agent3_input.evidence_package.run_id, result.request_id)
        self.assertEqual(agent4_input.original_hypothesis, "question")
        self.assertEqual(agent4_input.evidence_package.run_id, result.request_id)
        self.assertEqual(agent4_input.agent3_findings.run_id, result.request_id)

    def test_supported_verdict_with_needs_more_evidence_is_not_approved(self):
        orchestrator, _, _, _, judge = self.setup_pipeline(AUDIT_DIR)
        judge.evaluate.return_value = SimpleNamespace(
            status="NEEDS_MORE_EVIDENCE", administrative_decision="NEEDS_MORE_EVIDENCE",
            scientific_verdict="SUPPORTED", answer="Claim.",
        )
        result = orchestrator.run("question")
        self.assertEqual(result.scientific_verdict, "SUPPORTED")
        self.assertEqual(result.administrative_decision, "NEEDS_MORE_EVIDENCE")
        self.assertEqual(result.final_execution_status, "NEEDS_MORE_EVIDENCE")
        self.assertFalse(result.actual_answer_approved)
        self.assertTrue(result.abstained)
        self.assertFalse(result.technical_execution_failure)
        payload = json.loads(Path(result.audit_path).read_text(encoding="utf-8"))
        self.assertEqual(payload["scientific_verdict"], "SUPPORTED")
        self.assertEqual(payload["administrative_decision"], "NEEDS_MORE_EVIDENCE")
        self.assertFalse(payload["actual_answer_approved"])

    def test_provider_failure_can_coexist_with_safe_scientific_abstention(self):
        retriever = KnowledgeAgent()
        def retrieval(question, **kwargs):
            return SimpleNamespace(
                compound_data={}, dailymed_data={"label_status": "SKIPPED"},
                source_status={"pubmed": "ERROR"}, provider_timings=[], source_records=[], graph_data={},
                evidence_package=EvidencePackage(
                    original_hypothesis=question, router_extraction={}, compounds={}, run_id=kwargs["run_id"],
                ),
            )
        retriever.retrieve_hypothesis = Mock(side_effect=retrieval)
        retriever.assess_evidence = Mock(return_value={"status": "INSUFFICIENT_EVIDENCE"})
        interpreter = Mock()
        interpreter.interpret.return_value = SimpleNamespace(status="COMPLETED", claims=[], structured_summary={})
        verifier = Mock()
        verifier.verify.side_effect = lambda agent3_input, **kwargs: {
            "status": "UNAVAILABLE", "run_id": agent3_input.run_id,
            "original_hypothesis_search": {"status": "UNAVAILABLE", "provider_errors": {"PubMed": "ProxyError"}},
            "counter_evidence_searches": [], "claims": [],
        }
        judge = Mock()
        orchestrator = ResearchOrchestrator(retriever, interpreter, verifier, judge, audit_dir=AUDIT_DIR)

        result = orchestrator.run("Ibuprofen inhibits prostaglandin synthesis via COX-2.")

        self.assertEqual(result.status, "ABSTAIN")
        self.assertTrue(result.abstained)
        self.assertEqual(result.scientific_verdict, "NOT_EVALUABLE")
        self.assertEqual(result.administrative_decision, "NOT_EVALUABLE")
        self.assertEqual(result.source_status["pubmed"], "ERROR")
        self.assertTrue(result.technical_execution_failure)
        self.assertFalse(result.actual_answer_approved)
        judge.evaluate.assert_not_called()
        payload = json.loads(Path(result.audit_path).read_text(encoding="utf-8"))
        self.assertTrue(payload["technical_execution_failure"])
        self.assertTrue(payload["abstained"])
        self.assertEqual(payload["scientific_verdict"], "NOT_EVALUABLE")

    def test_empty_provider_result_is_not_a_technical_failure(self):
        from agents.orchestrator import _has_provider_failure
        self.assertFalse(_has_provider_failure({"pubmed": "EMPTY_RESULTS"}, {
            "status": "INSUFFICIENT_EVIDENCE", "provider_errors": {},
        }))

    def test_mocked_full_flow_audits_search_paths_scoring_and_scientific_checks(self):
        retriever = Mock()
        retriever.search.return_value = [{"evidence_id": "ev-1", "provider": "PubMed", "text": "Aspirin experimental study reports a measured cyclooxygenase endpoint."}]
        retriever.assess_evidence.return_value = ASSESSMENT
        interpreter = Mock()
        interpreter.interpret.return_value = SimpleNamespace(
            status="COMPLETED", structured_summary={}, claims=[{
                "claim_id": "a2-1", "text": "Aspirin inhibits cyclooxygenase.",
                "claim_type": "finding", "evidence_ids": ["ev-1"],
            }], raw_response={"model": "ChemLLM"},
        )
        verifier = Mock()

        def verify(agent3_input, **kwargs):
            rid = agent3_input.run_id
            candidate = {
                "evidence_id": f"{rid}:agent3:source", "run_id": rid,
                "provider": "Europe PMC", "retrieval_agent": "agent3", "retrieval_path": "CLAIM",
                "title": "Aspirin mechanism study", "abstract": "Experimental cyclooxygenase result.",
                "claim_ids": ["a2-1"],
            }
            claim_result = SimpleNamespace(
                claim_id="a2-1", path_type="CLAIM", run_id=rid, status="RECORDS_FOUND",
                records=[candidate], evidence_ids=[candidate["evidence_id"]], provider_errors={},
                query="aspirin cyclooxygenase", query_history=["aspirin cyclooxygenase"], attempt_count=1,
            )
            original = SimpleNamespace(
                path_type="ORIGINAL_HYPOTHESIS", run_id=rid, status="RECORDS_FOUND",
                records=[candidate], evidence_ids=[candidate["evidence_id"]], query="aspirin mechanism",
                query_history=["aspirin mechanism"], provider_errors={}, attempt_count=1,
            )
            counter = SimpleNamespace(
                path_type="COUNTER_EVIDENCE", run_id=rid, status="RECORDS_FOUND",
                records=[candidate], evidence_ids=[candidate["evidence_id"]], query="aspirin no effect",
                query_history=["aspirin no effect"], provider_errors={}, attempt_count=1,
            )
            return SimpleNamespace(
                status="CLAIM_VERIFICATION_COMPLETED", claim_path_status="CLAIM_VERIFICATION_COMPLETED",
                run_id=rid, claims=[claim_result], claim_searches=[claim_result],
                original_hypothesis_search=original, counter_evidence_searches=[counter], warnings=[],
            )

        verifier.verify.side_effect = verify
        payload = {
            "claims": [{
                "claim_id": "a2-1", "scientific_outcome": "SUPPORTED",
                "rationale": "The cited study supports this mechanism.", "evidence_ids": ["ev-1"],
                "evidence_relations": [{"evidence_id": "ev-1", "relation": "RELEVANT_SUPPORTING", "rationale": "Direct mechanism passage."}],
            }],
            "rs_components": {component: {
                "value": 4, "evidence_ids": ["ev-1"],
                "rationale": "Direct source details are present.", "assessment_status": "ASSESSED",
            } for component in (
                "objective_endpoint", "compound_identity", "modification_combination", "target_pathway",
                "model_species_conditions", "measured_outcome", "claim_finding_correspondence",
            )},
            "scientific_audit": [{
                "audit_item": item, "expected": "Study detail required by query", "observed": "Reported source detail",
                "evidence_ids": ["ev-1"], "rationale": "Compared with the original source.", "status": "PASS",
            } for item in (
                "compound_identity", "modification_or_combination", "experimental_endpoint",
                "experimental_model_species", "study_type", "measured_outcomes", "conclusion_scope",
            )],
            "answer": "Aspirin inhibits cyclooxygenase.",
        }
        judge = JudgeAgent(Mock())
        judge.client.chat.return_value = SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(payload), raw={"done": True})
        orchestrator = ResearchOrchestrator(retriever, interpreter, verifier, judge, audit_dir=AUDIT_DIR)
        run = orchestrator.run("How does aspirin work?")
        self.assertEqual(run.status, "APPROVED")
        self.assertEqual(run.verification.status, "CLAIM_VERIFICATION_COMPLETED")
        self.assertEqual(run.scientific_verdict, "SUPPORTED")
        self.assertEqual(len(run.rs_components), 7)
        self.assertEqual(len(run.scientific_audit), 7)
        audited = json.loads(Path(run.audit_path).read_text(encoding="utf-8"))
        self.assertEqual(audited["verification"]["original_hypothesis_search"]["path_type"], "ORIGINAL_HYPOTHESIS")
        self.assertEqual(len(audited["verification"]["claim_searches"]), 1)
        self.assertEqual(len(audited["verification"]["counter_evidence_searches"]), 1)
        self.assertEqual(audited["score_breakdown"]["method"], "agent4_alignment_v1")

    def test_agent3_ablation_skips_judge_and_is_recorded(self):
        retriever = Mock()
        retriever.search.return_value = EVIDENCE
        retriever.assess_evidence.return_value = ASSESSMENT
        interpreter = Mock()
        interpreter.interpret.return_value = SimpleNamespace(
            status="COMPLETED", claims=[CLAIM], structured_summary={"summary_text": "Draft."},
        )
        verifier = Mock()
        judge = Mock()
        orchestrator = ResearchOrchestrator(
            retriever, interpreter, verifier, judge, audit_dir=AUDIT_DIR,
            enable_agent3=False, enable_agent4=False,
        )

        result = orchestrator.run("How does aspirin work?")

        self.assertEqual(result.status, "ABSTAIN")
        self.assertEqual(result.verification["status"], "SKIPPED_ABLATION")
        self.assertEqual(result.experiment_config["agent3_independent_verification"], False)
        verifier.verify.assert_not_called()
        judge.evaluate.assert_not_called()
        self.assertEqual(
            [item["status"] for item in result.execution_path if item["stage"] in {"agent3", "agent4"}],
            ["skipped", "skipped"],
        )

    def test_workflow_a_never_invokes_agents_2_3_4(self):
        orchestrator, retriever, interpreter, verifier, judge = self.setup_pipeline(AUDIT_DIR)
        result = orchestrator.run("What is aspirin?")
        self.assertEqual(result.workflow, "A")
        retriever.search.assert_called_once()
        interpreter.interpret.assert_not_called()
        verifier.verify.assert_not_called()
        judge.evaluate.assert_not_called()

    def test_insufficient_local_retrieval_still_runs_independent_search_paths(self):
        orchestrator, retriever, interpreter, verifier, judge = self.setup_pipeline(AUDIT_DIR)
        retriever.assess_evidence.return_value = {"status": "INSUFFICIENT_EVIDENCE"}
        result = orchestrator.run("absent topic")
        self.assertEqual(result.status, "ABSTAIN")
        interpreter.interpret.assert_called_once()
        self.assertEqual(result.interpretation.status, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.interpretation.claims, [])
        verifier.verify.assert_called_once()
        judge.evaluate.assert_not_called()
        agent3_input = verifier.verify.call_args.args[0]
        self.assertEqual(agent3_input.agent2_claims, [])
        self.assertIsNone(agent3_input.agent2_summary)

    def test_agent3_failure_cannot_return_approval(self):
        orchestrator, _, _, verifier, judge = self.setup_pipeline(AUDIT_DIR)
        verifier.verify.side_effect = TimeoutError()
        judge.evaluate.return_value = SimpleNamespace(status="APPROVED", answer="Claim.")
        result = orchestrator.run("question")
        self.assertEqual(result.status, "NEEDS_MORE_EVIDENCE")
        self.assertEqual(result.stage_errors["agent3"], "TimeoutError")
        self.assertEqual(result.verification["status"], "FAILED")
        self.assertEqual(result.administrative_decision, "APPROVED")
        self.assertEqual(result.final_execution_status, "NEEDS_MORE_EVIDENCE")
        self.assertFalse(result.actual_answer_approved)
        self.assertTrue(result.technical_execution_failure)

    def test_agent2_error_fails_closed(self):
        orchestrator, _, interpreter, verifier, judge = self.setup_pipeline(AUDIT_DIR)
        interpreter.interpret.side_effect = Agent2OutputInvalid(
            "invalid output", raw_response={"model": "ChemLLM", "done_reason": "length"}, raw_content="{"
        )
        result = orchestrator.run("question")
        self.assertEqual(result.status, "PARTIAL")
        self.assertEqual(result.stage_errors["agent2"], "Agent2OutputInvalid")
        self.assertEqual(result.stage_error_details["agent2"]["message"], "invalid output")
        self.assertEqual(result.stage_error_details["agent2"]["raw_content"], "{")
        payload = json.loads(Path(result.audit_path).read_text(encoding="utf-8"))
        self.assertEqual(payload["interpretation"]["raw_response"]["done_reason"], "length")
        verifier.verify.assert_called_once()
        self.assertEqual(verifier.verify.call_args.args[0].agent2_failure, "Agent2OutputInvalid")
        self.assertEqual(list(verifier.verify.call_args.args[0].agent2_claims), [])
        self.assertIsNone(verifier.verify.call_args.args[0].agent2_summary)
        judge.evaluate.assert_not_called()
        self.assertEqual(result.scientific_verdict, "NOT_EVALUABLE")
        self.assertEqual(result.score_breakdown["method"], "agent4_alignment_v1")
        self.assertEqual(result.relevance_score_status, "NOT_EVALUABLE")

    def test_legacy_retrieval_records_without_relevance_labels_stay_unclassified(self):
        retriever = Mock()
        retriever.search.return_value = [{
            "evidence_id": "legacy-1", "provider": "PubMed",
            "source_title": "A researcher's career profile",
            "text": "A profile mentions career stability and an introduction to the laboratory.",
        }]
        retriever.assess_evidence.return_value = ASSESSMENT
        model_client = Mock()
        interpreter = ChemistryPharmacologyAgent(model_client)
        verifier = Mock()
        verifier.verify.return_value = SimpleNamespace(status="COMPLETED", claims=[])
        judge = Mock()
        orchestrator = ResearchOrchestrator(
            retriever, interpreter, verifier, judge, audit_dir=AUDIT_DIR,
        )

        result = orchestrator.run(
            "Introducing fluorine into a molecule can improve metabolic stability, binding affinity or pharmacokinetic properties."
        )

        self.assertEqual(result.evidence[0]["relevance_category"], "UNCLASSIFIED")
        self.assertEqual(result.interpretation.status, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.interpretation.claims, [])
        model_client.chat.assert_not_called()
        verifier.verify.assert_called_once()
        judge.evaluate.assert_not_called()

    def test_judge_error_abstains(self):
        orchestrator, _, _, _, judge = self.setup_pipeline(AUDIT_DIR)
        judge.evaluate.side_effect = ValueError()
        result = orchestrator.run("question")
        self.assertEqual(result.status, "ABSTAIN")
        self.assertEqual(result.stage_errors["agent4"], "ValueError")
        self.assertEqual(Path(result.audit_path).parent, AUDIT_DIR)


if __name__ == "__main__":
    unittest.main()
