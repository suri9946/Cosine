"""Shared ChemLLM runtime (serialized, no collision) and the Agent 1 -> Agent 2 handoff."""

import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agents.agent1_research_agent import ToolUsingResearchAgent
from agents.knowledge_agent import KnowledgeAgent
from agents.model_runtime import ChemLLMRuntime, SerializedOllamaClient
from agents.ollama_client import OllamaChatResponse, OllamaClient
from agents.orchestrator import ResearchOrchestrator
from agents.retrieval.source_record import EvidencePackage, verify_frozen
from tests.test_agent1_tool_research import (
    DIRECT, PLAN, QUESTION, FakeConnectors, ScriptedLLM, call, search_map, small_budgets,
)

AUDIT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "handoff_test"


def fake_response(content="{}"):
    return OllamaChatResponse(content=content, model="m", raw={}) if "raw" in OllamaChatResponse.__dataclass_fields__ \
        else OllamaChatResponse(content=content, model="m")


class SharedRuntime(unittest.TestCase):
    def test_inference_is_serialized_across_agent_sessions(self):
        client = SerializedOllamaClient(serialize=True)
        runtime = ChemLLMRuntime(client)
        state = {"active": 0, "max": 0}
        guard = threading.Lock()

        def slow_chat(self, *a, **k):
            with guard:
                state["active"] += 1
                state["max"] = max(state["max"], state["active"])
            time.sleep(0.05)
            with guard:
                state["active"] -= 1
            return fake_response('{"ok": true}')

        agent1 = runtime.session("agent1_retrieval", "sys1")
        agent2 = runtime.session("agent2_interpretation", "sys2")
        with patch.object(OllamaClient, "chat", slow_chat):
            threads = [threading.Thread(target=lambda s=s: [s.generate_json("x", {"type": "object"}) for _ in range(3)])
                       for s in (agent1, agent2)]
            [t.start() for t in threads]
            [t.join() for t in threads]
        self.assertEqual(state["max"], 1)
        self.assertEqual(client.inference_calls, 6)
        self.assertEqual(client.max_concurrent_observed, 1)

    def test_sessions_are_independent_and_share_one_model_and_client(self):
        runtime = ChemLLMRuntime(SerializedOllamaClient(serialize=True))
        a, b = runtime.session("agent1_retrieval", "A"), runtime.session("agent2_interpretation", "B")
        self.assertIsNot(a, b)
        self.assertIsNot(a.transcript, b.transcript)
        self.assertEqual((a.system_prompt, b.system_prompt), ("A", "B"))
        self.assertIs(a.runtime, b.runtime)
        with patch.object(OllamaClient, "chat", lambda self, *x, **k: fake_response('{"a": 1}')):
            a.generate_json("only for agent one", {"type": "object"})
        self.assertEqual(len(a.transcript), 2)
        self.assertEqual(b.transcript, [])

    def test_session_records_model_wall_and_ollama_load_inference_durations(self):
        runtime = ChemLLMRuntime(SerializedOllamaClient(serialize=True))
        session = runtime.session("agent1_retrieval", "system")
        response = OllamaChatResponse(
            model="configured-model", content='{"ok": true}',
            raw={"total_duration": 12_000_000, "load_duration": 2_000_000,
                 "prompt_eval_duration": 3_000_000, "eval_duration": 7_000_000},
        )
        with patch.object(OllamaClient, "chat", return_value=response):
            session.generate_json("prompt", {"type": "object"})
        self.assertEqual(session.calls, 1)
        self.assertEqual(session.attempts, 1)
        self.assertEqual(session.call_metrics[0]["ollama_total_ms"], 12)
        self.assertEqual(session.call_metrics[0]["ollama_load_ms"], 2)
        self.assertEqual(session.call_metrics[0]["ollama_prompt_eval_ms"], 3)
        self.assertEqual(session.call_metrics[0]["ollama_eval_ms"], 7)
        self.assertGreaterEqual(session.call_metrics[0]["wall_ms"], 0)

    def test_serialization_can_be_disabled_by_environment(self):
        with patch.dict("os.environ", {"COSIN_SERIALIZE_INFERENCE": "false"}):
            self.assertFalse(SerializedOllamaClient().serialize)
        with patch.dict("os.environ", {"COSIN_SERIALIZE_INFERENCE": "true"}):
            self.assertTrue(SerializedOllamaClient().serialize)

    def test_orchestrator_uses_one_chemllm_client_for_agent1_and_agent2(self):
        orchestrator = ResearchOrchestrator()
        self.assertIs(orchestrator.llm.client, orchestrator.interpreter.client)
        self.assertEqual(orchestrator.llm.model, orchestrator.interpreter.model)
        self.assertIsInstance(orchestrator.retriever.research_agent, ToolUsingResearchAgent)
        self.assertIs(orchestrator.retriever.research_agent.llm, orchestrator.llm)
        self.assertNotEqual(orchestrator.judge.model, orchestrator.llm.model)  # Agent 4 keeps its own judge model

    def test_agent2_generation_is_bounded_and_timeout_is_generous(self):
        orchestrator = ResearchOrchestrator()
        self.assertEqual(orchestrator.interpreter.max_tokens, 2048)
        self.assertEqual(orchestrator.interpreter.recovery_max_tokens, 1024)
        self.assertGreaterEqual(orchestrator.llm.client.timeout[1], 420)

    def test_agent2_reads_literature_not_hazard_pages_for_a_hypothesis_question(self):
        from agents.chemistry_pharmacology_agent import _NEEDS_NON_LITERATURE_CONTEXT as needs
        self.assertIsNone(needs.search("Adding a fluorine group to aspirin improves anti-inflammatory activity."))
        self.assertTrue(needs.search("Is paracetamol hepatotoxicity dose dependent? What does the label warn?"))
        self.assertTrue(needs.search("What is the molecular weight of aspirin?"))

    def test_agent2_has_no_retrieval_tools(self):
        from agents.chemistry_pharmacology_agent import ChemistryPharmacologyAgent
        agent = ChemistryPharmacologyAgent()
        for forbidden in ("search", "retrieve", "tools", "tool_runtime", "connectors", "research_agent"):
            self.assertFalse(hasattr(agent, forbidden), forbidden)


class OrchestratedHandoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        for path in AUDIT_DIR.glob("*.json"):
            path.unlink()

    def _orchestrator(self):
        llm = ScriptedLLM(plan=[PLAN], actions=[call("pubmed_search", query="aspirin fluorination anti-inflammatory", purpose="modification")])
        conn = FakeConnectors(pubmed=search_map({"fluor": [DIRECT]}))
        research = ToolUsingResearchAgent(llm, connectors=conn, budgets=small_budgets(), enable_kg=False)
        retriever = KnowledgeAgent(research_agent=research)
        seen = {}

        def interpret(question, evidence, **kwargs):
            package = kwargs["evidence_package"]
            seen["package"] = package
            seen["evidence"] = evidence
            seen["frozen_ok_at_agent2"] = package.frozen_digest != ""
            return SimpleNamespace(status="COMPLETED", claims=[], raw_response={"model": "m"}, structured_summary={})

        interpreter = Mock()
        interpreter.interpret.side_effect = interpret
        verifier = Mock()
        verifier.verify.return_value = SimpleNamespace(status="COMPLETED", claims=[])
        judge = Mock()
        judge.evaluate.return_value = SimpleNamespace(status="ABSTAIN", answer="")
        orch = ResearchOrchestrator(retriever, interpreter, verifier, judge, audit_dir=AUDIT_DIR)
        return orch, seen, conn

    def test_workflow_b_runs_agent1_loop_then_hands_agent2_a_stripped_copy(self):
        orchestrator, seen, conn = self._orchestrator()
        result = orchestrator.run(QUESTION)
        self.assertEqual(result.workflow, "B")
        self.assertIn(("pubmed", "aspirin fluorination anti-inflammatory"), conn.calls)
        package = seen["package"]
        self.assertIsInstance(package, EvidencePackage)
        self.assertEqual(package.tool_call_history, [])
        self.assertEqual(package.retrieval_plan, {})
        self.assertEqual(package.agent1_model, {})
        self.assertEqual(package.run_id, result.request_id)
        self.assertEqual(package.router_extraction["requested_compounds"], ["aspirin"])
        self.assertEqual(package.router_extraction["intent_type"], "CHEMICAL_MODIFICATION")  # what Agent 2's gate reads
        self.assertEqual(package.router_extraction["proposed_modification"], "fluorination")
        self.assertEqual(package.router_extraction["compounds"], ["aspirin"])
        self.assertTrue(all(getattr(r, "run_id", result.request_id) == result.request_id
                            for r in package.direct_studies + package.related_studies + package.individual_compound_studies))

    def test_audit_keeps_agent1_trace_and_deterministic_agent0_query(self):
        orchestrator, _, _ = self._orchestrator()
        result = orchestrator.run(QUESTION)
        import json
        payload = json.loads(Path(result.audit_path).read_text(encoding="utf-8"))
        self.assertEqual(payload["router_result"]["research_query"]["parent_compound"], "aspirin")
        pkg = payload["evidence_package"]
        self.assertIn(pkg["retrieval_mode"], {"CHEMLLM_TOOL_LOOP", "CHEMLLM_TOOL_LOOP_PYTHON_GAP_FILL"})
        self.assertTrue(pkg["tool_call_history"])
        self.assertTrue(pkg["frozen_digest"])
        self.assertEqual(payload["experiment_config"]["models"]["agent0"]["configured_model"], None)
        self.assertTrue(payload["experiment_config"]["models"]["agent1"]["shared_model_with_agent2"])

    def test_workflow_a_never_touches_chemllm(self):
        llm = ScriptedLLM()
        research = ToolUsingResearchAgent(llm, connectors=FakeConnectors(), budgets=small_budgets(), enable_kg=False)
        retriever = KnowledgeAgent(research_agent=research)
        with patch.object(KnowledgeAgent, "retrieve_factual") as factual:
            factual.return_value = SimpleNamespace(
                question="What is aspirin?", compound_name="aspirin", workflow="A", intent_type="FACTUAL_LOOKUP",
                selected_sources=[], source_records=[], compound_data={}, dailymed_data={}, source_status={},
                adapter_errors={}, provider_timings=[], evidence_package=None, graph_data={})
            orch = ResearchOrchestrator(retriever, Mock(), Mock(), Mock(), audit_dir=AUDIT_DIR)
            orch.run("What is aspirin?")
        self.assertEqual(llm.sessions, [])  # no ChemLLM session was opened
        orch.interpreter.interpret.assert_not_called()

    def test_tampering_with_the_package_during_agent2_fails_closed(self):
        orchestrator, seen, _ = self._orchestrator()
        original = orchestrator.interpreter.interpret.side_effect

        def tamper(question, evidence, **kwargs):
            # a buggy/hostile Agent 2 mutating the frozen original via the retriever's cached result
            retrieval = orchestrator.retriever._last_retrieval
            retrieval.evidence_package.missing_evidence.append("tampered")
            return original(question, evidence, **kwargs)

        orchestrator.interpreter.interpret.side_effect = tamper
        result = orchestrator.run(QUESTION)
        self.assertNotEqual(result.status, "APPROVED")
        self.assertIn("evidence_package", result.stage_errors)


if __name__ == "__main__":
    unittest.main()


class GroundedAgent2Summary(unittest.TestCase):
    """Agent 2 gives an evidence-only summary of Agent 1's evidence when the model output is unusable."""

    QUESTION = "Adding a fluorine group to aspirin improves anti-inflammatory activity."
    ROUTER = {"intent_type": "CHEMICAL_MODIFICATION", "proposed_modification": "fluorination", "compounds": ["aspirin"]}
    TEXT = ("RESULTS: Aspirin exerts anti-inflammatory activity by irreversible acetylation of cyclooxygenase enzymes. "
            "The study enrolled adult volunteers over twelve weeks. Fluoride content of the water supply was recorded.")

    def _evidence(self, category="INDIRECT_MECHANISTIC_EVIDENCE", stance="neutral"):
        return [{"evidence_id": "e1", "provider": "pubmed", "source_title": "Aspirin mechanism", "text": self.TEXT,
                 "relevance_category": category, "stance": stance, "compound_name": "aspirin"}]

    def _run(self, content, raw=None, evidence=None):
        from agents.chemistry_pharmacology_agent import ChemistryPharmacologyAgent
        client = Mock()
        client.chat.return_value = SimpleNamespace(model="m", content=content, raw=raw if raw is not None else {"done": True})
        package = {"run_id": "r1", "router_extraction": self.ROUTER, "related_studies": evidence or self._evidence(),
                   "missing_evidence": ["No retrieved study evaluates fluorination of aspirin."]}
        result = ChemistryPharmacologyAgent(client).interpret(
            self.QUESTION, evidence or self._evidence(), compound_name="aspirin", compound_names=["aspirin"],
            evidence_package=package, run_id="r1")
        return result, client

    def test_truncated_model_output_yields_verbatim_evidence_summary(self):
        result, client = self._run('{"claims": [{"text": "Asp', raw={"done": False, "done_reason": "length"})
        self.assertEqual(result.status, "COMPLETED")
        self.assertEqual(client.chat.call_count, 2)  # first attempt and the one bounded repair
        self.assertEqual(result.structured_summary["generation_mode"], "EXTRACTIVE_FROM_AGENT1_EVIDENCE")
        self.assertEqual(len(result.claims), 1)
        claim = result.claims[0]
        self.assertIn(claim["text"], self.TEXT)  # verbatim sentence from the supplied record, nothing invented
        self.assertEqual(claim["evidence_ids"], ["e1"])
        self.assertEqual(claim["evidence_directness"], "indirect")
        self.assertTrue(claim["requires_verification"])
        self.assertTrue(any("not used" in w for w in result.warnings))

    def test_summary_cites_only_supplied_evidence_and_states_agent1_gaps(self):
        result, _ = self._run("not json at all")
        summary = result.structured_summary["summary_text"]
        self.assertIn("[E1]", summary)
        self.assertIn("No retrieved study evaluates fluorination of aspirin", summary)
        self.assertNotIn("Fluoride content", result.claims[0]["text"])  # unrelated sentence is not picked
        for citation in result.structured_summary["summary_citations"]:
            self.assertEqual(citation["evidence_id"], "e1")

    def test_every_claim_sentence_is_in_the_cited_record(self):
        result, _ = self._run("not json at all")
        for claim in result.claims:
            self.assertTrue(all(claim["text"].rstrip(".").replace("...", "") in self.TEXT or claim["text"] in self.TEXT
                                for _ in claim["evidence_ids"]))

    def test_no_qualifying_sentence_reports_an_evidence_gap_not_a_made_up_summary(self):
        unrelated = [{"evidence_id": "e1", "provider": "pubmed", "source_title": "Water study",
                      "text": "The study enrolled adult volunteers over twelve weeks and recorded outcomes weekly in clinics.",
                      "relevance_category": "INDIRECT_MECHANISTIC_EVIDENCE", "compound_name": "aspirin"}]
        result, _ = self._run("not json at all", evidence=unrelated)
        self.assertEqual(result.status, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.claims, [])

    def test_request_failure_still_fails_closed(self):
        from agents.chemistry_pharmacology_agent import ChemistryPharmacologyAgent
        from agents.ollama_client import OllamaUnavailable
        client = Mock()
        client.chat.side_effect = OllamaUnavailable("down")
        with self.assertRaises(OllamaUnavailable):
            ChemistryPharmacologyAgent(client).interpret(self.QUESTION, self._evidence(), compound_name="aspirin",
                                                         compound_names=["aspirin"])


class Agent3AndJudgeCompareAgent1Evidence(unittest.TestCase):
    """Agent 3 re-checks the Agent 1 records Agent 2 cited; the Judge compares them with Agent 3's own findings."""

    RUN = "cmp-run"
    SENTENCE = "Aspirin inhibits cyclooxygenase and reduces prostaglandin synthesis in inflamed tissue."

    def _package(self):
        from agents.retrieval.source_record import EvidencePackage, make_source_record
        source = make_source_record(provider="PubMed", source_url="https://example.test/a", title="Aspirin COX",
                                    content=self.SENTENCE + " Other unrelated sentence here.",
                                    compound_name="aspirin", run_id=self.RUN)
        package = EvidencePackage(original_hypothesis="aspirin", router_extraction={}, compounds={},
                                  run_id=self.RUN, related_studies=[source])
        return package, source

    def test_agent3_flags_claims_grounded_or_not_in_agent1_records(self):
        from agents.literature_verification_agent import verify_agent1_evidence
        package, source = self._package()
        checks = {c["claim_id"]: c for c in verify_agent1_evidence(package, [
            {"claim_id": "ok", "text": self.SENTENCE, "evidence_ids": [source.record_id]},
            {"claim_id": "invented", "text": "Fluorination triples potency in rats.", "evidence_ids": [source.record_id]},
            {"claim_id": "unknown", "text": self.SENTENCE, "evidence_ids": ["not-in-package"]},
            {"claim_id": "uncited", "text": self.SENTENCE, "evidence_ids": []},
        ])}
        self.assertEqual(checks["ok"]["status"], "GROUNDED_IN_AGENT1_EVIDENCE")
        self.assertTrue(checks["ok"]["records"][0]["verbatim_in_source"])
        self.assertEqual(checks["invented"]["status"], "NOT_GROUNDED")
        self.assertEqual(checks["unknown"]["status"], "NOT_GROUNDED")
        self.assertFalse(checks["unknown"]["records"][0]["in_agent1_package"])
        self.assertEqual(checks["uncited"]["status"], "NO_CITED_EVIDENCE")

    def test_judge_comparison_classifies_agent1_vs_agent3(self):
        from agents.contracts import Agent4Input
        from agents.judge_agent import compare_agent1_agent3
        package, source = self._package()
        mk = lambda cid, sup, con, status="RECORDS_FOUND": SimpleNamespace(
            claim_id=cid, status=status, records=[{"evidence_id": f"a3-{cid}"}] if sup or con else [],
            supporting_records=[{}] * sup, contradicting_records=[{}] * con, provider_errors={})
        findings = SimpleNamespace(
            run_id=self.RUN, status="COMPLETED",
            claims=[mk("c1", 1, 0), mk("c2", 0, 1), mk("c3", 0, 0, "NO_RECORDS"), mk("c4", 1, 1)],
            counter_evidence_searches=[],
            agent1_evidence_checks=[{"claim_id": c, "status": "GROUNDED_IN_AGENT1_EVIDENCE"} for c in ("c1", "c2", "c3", "c4")],
        )
        handoff = Agent4Input(
            run_id=self.RUN, original_hypothesis="aspirin", evidence_package=package, agent2_summary={},
            agent2_claims=[{"claim_id": c, "text": c, "evidence_ids": [source.record_id]} for c in ("c1", "c2", "c3", "c4")],
            agent3_findings=findings)
        rows = {r["claim_id"]: r for r in compare_agent1_agent3(handoff)["claims"]}
        self.assertEqual(rows["c1"]["outcome"], "CORROBORATED_BY_AGENT3")
        self.assertEqual(rows["c2"]["outcome"], "AGENT3_CONTRADICTS")
        self.assertEqual(rows["c3"]["outcome"], "AGENT1_ONLY_NO_INDEPENDENT_SUPPORT")
        self.assertEqual(rows["c4"]["outcome"], "MIXED")
        self.assertEqual(rows["c1"]["agent1_cited_evidence_ids"], [source.record_id])

    def test_comparison_is_reported_in_score_breakdown_without_changing_scores(self):
        from agents.contracts import Agent4Input
        from agents.judge_agent import JudgeAgent
        package, source = self._package()
        findings = SimpleNamespace(run_id=self.RUN, status="COMPLETED", claims=[], counter_evidence_searches=[],
                                   agent1_evidence_checks=[])
        handoff = Agent4Input(run_id=self.RUN, original_hypothesis="aspirin", evidence_package=package,
                              agent2_summary={}, agent2_claims=[], agent3_findings=findings)
        rs, ds, breakdown = JudgeAgent._calculate_rs_ds(handoff, [], [])
        self.assertIsNone(ds)
        self.assertNotIn("evidence_comparison", breakdown)  # added only by evaluate(); formulas untouched
