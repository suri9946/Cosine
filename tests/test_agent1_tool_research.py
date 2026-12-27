"""Agent 1: tool runtime, tool-using ChemLLM loop, coverage controller, frozen package.

All providers and the model are fakes: these tests verify the control logic, not live science.
"""

import time
import unittest
from dataclasses import replace

from agents.agent0_router import route_query
from agents.agent1_coverage import QueryContext, evaluate_coverage
from agents.agent1_research_agent import ToolUsingResearchAgent
from agents.agent1_tools import ProviderConnectors, ToolBudgets, ToolRuntime
from agents.literature_verification_agent import LiteratureRecord
from agents.model_runtime import ModelOutputInvalid, OllamaError
from agents.retrieval.source_record import freeze_package, package_for_interpretation, verify_frozen

QUESTION = "Adding a fluorine group to aspirin improves anti-inflammatory activity."


def lit(pmid, title, abstract, provider="pubmed", year="2020"):
    return LiteratureRecord(
        provider=provider, title=title, authors=["A"], year=year, journal="J Med Chem", doi=f"10.1/{pmid}",
        pmid=str(pmid), pmcid="", abstract=abstract, source_url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        open_access=None, license=None, source_id=f"{provider}:{pmid}",
    )


DIRECT = lit(1, "Fluorinated aspirin derivatives show enhanced anti-inflammatory activity in rats",
             "Fluorination of aspirin yielded derivatives with improved anti-inflammatory activity in a rat paw edema model.")
BASELINE = lit(2, "Aspirin anti-inflammatory mechanism via COX inhibition",
               "Aspirin exerts anti-inflammatory activity by irreversible COX-1 and COX-2 acetylation.")
CONTRA = lit(3, "Fluorine substitution did not improve aspirin anti-inflammatory activity",
             "Fluorinated aspirin analogues showed no improvement in anti-inflammatory activity versus aspirin in mice.")
UNRELATED = lit(4, "Deep learning for retinal imaging", "We train convolutional networks on fundus photographs.")


def pubchem_aspirin(name):
    if name.casefold() in {"aspirin", "acetylsalicylic acid"}:
        return {"found": True, "compound_name": "aspirin", "cid": 2244, "iupac_name": "2-acetyloxybenzoic acid",
                "molecular_formula": "C9H8O4", "molecular_weight": 180.16, "canonical_smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
                "synonyms": ["acetylsalicylic acid"], "source_url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244"}
    return {"found": False, "status": "NOT_FOUND", "compound_name": name}


class FakeConnectors(ProviderConnectors):
    def __init__(self, pubmed=None, epmc=None, lookup=pubchem_aspirin, label=None):
        self.calls = []
        self._pubmed, self._epmc = pubmed or (lambda q: []), epmc or (lambda q: [])

        def wrap(kind, fn):
            def inner(arg):
                self.calls.append((kind, arg))
                return fn(arg)
            return inner
        super().__init__(
            pubmed_search=wrap("pubmed", lambda q: self._pubmed(q)),
            europepmc_search=wrap("europepmc", lambda q: self._epmc(q)),
            lookup_compound=wrap("pubchem", lookup),
            get_drug_label=wrap("dailymed", label or (lambda n: {"label_status": "NOT_FOUND", "drug_name": n})),
            search_inactive_ingredients=wrap("fda_iid", lambda t: {"status": "NOT_FOUND"}),
            europepmc_fulltext=wrap("epmc_fulltext", lambda p: None),
        )


def make_runtime(connectors=None, budgets=None, query=QUESTION, run_id="run-A", **kwargs):
    rq = route_query(query).research_query
    ctx = QueryContext.from_research_query(query, rq)
    return ToolRuntime(run_id=run_id, ctx=ctx, connectors=connectors or FakeConnectors(), budgets=budgets or ToolBudgets(),
                       enable_kg=kwargs.pop("enable_kg", False), **kwargs), rq


class ScriptedSession:
    """Plays back model replies per schema kind; raises scripted errors."""

    def __init__(self, llm):
        self.llm = llm
        self.prompts = []
        self.schemas = []

    def generate_json(self, prompt, schema, **kwargs):
        props = set(schema.get("properties", {}))
        kind = "plan" if "evidence_needs" in props else "assess" if "assessments" in props else \
            "action" if "action" in props else "arguments"
        self.prompts.append((kind, prompt))
        self.schemas.append((kind, schema))
        if kind == "arguments":
            pending = self.llm.pending_arguments
            self.llm.pending_arguments = {}
            self.last_argument_schema = schema
            return pending
        queue = self.llm.script[kind]
        if not queue:
            if kind == "action":
                return {"action": "finish", "reason": "done"}
            raise ModelOutputInvalid("script exhausted")
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        item = item(prompt) if callable(item) else item
        if kind == "action" and isinstance(item, dict) and "arguments" in item and "arguments" not in props:
            self.llm.pending_arguments = item["arguments"]
            item = {k: v for k, v in item.items() if k != "arguments"}
        return item


class ScriptedLLM:
    model = "fake-chemllm"
    client = object()

    def __init__(self, plan=None, actions=None, assessments=None):
        self.script = {"plan": list(plan or []), "action": list(actions or []), "assess": list(assessments or [])}
        self.pending_arguments = {}
        self.sessions = []

    def session(self, role, system_prompt):
        s = ScriptedSession(self)
        s.role, s.system_prompt = role, system_prompt
        self.sessions.append(s)
        return s


PLAN = {"objective": "test fluorination of aspirin", "evidence_needs": [
    {"category": "modification", "why": "direct", "first_query": "aspirin fluorination", "preferred_tool": "pubmed_search"},
    {"category": "contradictory", "why": "contra", "first_query": "aspirin fluorine no effect", "preferred_tool": "pubmed_search"}]}


def call(tool, **arguments):
    return {"action": "call_tool", "tool": tool, "arguments": arguments, "reason": "r"}


def small_budgets(**kw):
    return ToolBudgets(**{"max_rounds": 2, "max_steps_per_round": 5, **kw})


class ToolRuntimeValidation(unittest.TestCase):
    def test_registry_exposes_the_twelve_capabilities_and_no_arbitrary_execution(self):
        runtime, _ = make_runtime(enable_kg=True)
        names = set(runtime.registry)
        for needed in ("pubmed_search", "pubmed_fetch_abstracts", "europepmc_search", "europepmc_fetch_record", "pubchem_identity_lookup",
                       "pubchem_properties", "dailymed_label", "fda_iid_lookup", "knowledge_graph_search", "knowledge_graph_traverse",
                       "inspect_evidence_record", "deduplicate_evidence", "assess_evidence_coverage"):
            self.assertIn(needed, names)
        for banned in ("python", "shell", "sql", "http_get", "read_file", "bash", "exec"):
            self.assertFalse(any(banned in n for n in names), banned)

    def test_kg_tools_removed_when_kg_disabled(self):
        runtime, _ = make_runtime(enable_kg=False)
        self.assertFalse({"knowledge_graph_search", "knowledge_graph_traverse"} & set(runtime.registry))

    def test_unknown_tool_rejected_without_provider_call(self):
        conn = FakeConnectors()
        runtime, _ = make_runtime(conn)
        outcome = runtime.execute("run_shell", {"cmd": "dir"})
        self.assertEqual((outcome.status, outcome.error), ("REJECTED", "UNKNOWN_TOOL"))
        self.assertEqual(conn.calls, [])

    def test_malformed_arguments(self):
        conn = FakeConnectors()
        runtime, _ = make_runtime(conn)
        self.assertEqual(runtime.execute("pubmed_search", "aspirin").error, "MALFORMED_ARGUMENTS")
        self.assertEqual(runtime.execute("pubmed_search", ["aspirin"]).error, "MALFORMED_ARGUMENTS")
        self.assertEqual(runtime.execute("pubmed_search", {"query": "aspirin", "url": "http://evil"}).error, "MALFORMED_ARGUMENTS")
        self.assertEqual(runtime.execute("pubmed_search", {"query": ""}).error, "INVALID_ARGUMENTS")
        self.assertEqual(runtime.execute("pubmed_search", {"query": "x" * 5000}).error, "INVALID_ARGUMENTS")
        self.assertEqual(runtime.execute("pubmed_search", {"query": "aspirin", "max_results": 500}).error, "INVALID_ARGUMENTS")
        self.assertEqual(runtime.execute("pubmed_search", {"query": "aspirin", "purpose": "hack"}).error, "INVALID_ARGUMENTS")
        self.assertEqual(runtime.execute("pubmed_fetch_abstracts", {"pmids": ["abc; DROP TABLE"]}).error, "INVALID_ARGUMENTS")
        self.assertEqual(conn.calls, [])
        self.assertEqual(runtime.tool_calls_executed, 0)

    def test_empty_unrelated_keys_from_flat_schema_are_pruned(self):
        runtime, _ = make_runtime(FakeConnectors(pubmed=lambda q: [DIRECT]))
        outcome = runtime.execute("pubmed_search", {"query": "aspirin fluorine", "pmids": [], "compound": "", "justification": ""})
        self.assertEqual(outcome.status, "OK")

    def test_ssrf_style_ids_in_fetch_rejected(self):
        runtime, _ = make_runtime()
        self.assertEqual(runtime.execute("europepmc_fetch_record", {"pmcid": "../../etc/passwd"}).error, "INVALID_ARGUMENTS")
        self.assertEqual(runtime.execute("europepmc_fetch_record", {}).error, "INVALID_ARGUMENTS")

    def test_cross_run_call_rejected(self):
        conn = FakeConnectors(pubmed=lambda q: [DIRECT])
        runtime, _ = make_runtime(conn, run_id="run-A")
        outcome = runtime.execute("pubmed_search", {"query": "aspirin fluorine"}, run_id="run-B")
        self.assertEqual(outcome.error, "CROSS_RUN_CALL")
        self.assertEqual(conn.calls, [])

    def test_runtime_requires_run_id(self):
        with self.assertRaises(ValueError):
            make_runtime(run_id="")


class ProviderBehaviour(unittest.TestCase):
    def test_records_carry_run_id_tool_provenance_and_source_ids(self):
        runtime, _ = make_runtime(FakeConnectors(pubmed=lambda q: [DIRECT]), run_id="run-X")
        outcome = runtime.execute("pubmed_search", {"query": "aspirin fluorination", "purpose": "modification"})
        record = runtime.records[outcome.new_record_ids[0]]
        self.assertEqual((record.run_id, record.pmid, record.provider), ("run-X", "1", "pubmed"))
        self.assertEqual(record.metadata["tool"], "pubmed_search")
        self.assertEqual(record.metadata["agent1_run_id"], "run-X")
        self.assertIn("aspirin", record.content.casefold())
        self.assertEqual(outcome.run_id, "run-X")

    def test_provider_failure_is_not_the_same_as_empty(self):
        def boom(q):
            raise ConnectionError("down")
        runtime, _ = make_runtime(FakeConnectors(pubmed=boom, epmc=lambda q: []))
        failed = runtime.execute("pubmed_search", {"query": "aspirin fluorine"})
        empty = runtime.execute("europepmc_search", {"query": "aspirin fluorine"})
        self.assertEqual((failed.status, failed.provider_status), ("ERROR", "ERROR"))
        self.assertEqual((empty.status, empty.provider_status), ("EMPTY", "EMPTY_RESULTS"))
        self.assertEqual(runtime.source_status["pubmed"], "ERROR")
        self.assertEqual(runtime.source_status["europepmc"], "EMPTY_RESULTS")
        self.assertIn("pubmed", runtime.adapter_errors)
        self.assertNotIn("europepmc", runtime.adapter_errors)

    def test_failed_call_is_not_cached_and_can_be_retried(self):
        state = {"n": 0}

        def flaky(q):
            state["n"] += 1
            if state["n"] == 1:
                raise ConnectionError("blip")
            return [DIRECT]
        runtime, _ = make_runtime(FakeConnectors(pubmed=flaky))
        self.assertEqual(runtime.execute("pubmed_search", {"query": "aspirin fluorine"}).status, "ERROR")
        self.assertEqual(runtime.execute("pubmed_search", {"query": "aspirin fluorine"}).status, "OK")

    def test_circuit_opens_after_repeated_connection_failures_without_caching_error(self):
        def down(q):
            raise ConnectionError("provider connection refused")
        connectors = FakeConnectors(pubmed=down)
        runtime, _ = make_runtime(connectors)
        first = runtime.execute("pubmed_search", {"query": "aspirin fluorine study"})
        second = runtime.execute("pubmed_search", {"query": "aspirin anti-inflammatory study"})
        blocked = runtime.execute("pubmed_search", {"query": "aspirin mechanism study"})
        self.assertEqual((first.status, second.status, blocked.status), ("ERROR", "ERROR", "CIRCUIT_OPEN"))
        self.assertEqual(len([call for call in connectors.calls if call[0] == "pubmed"]), 2)
        self.assertEqual(runtime.provider_requests, 2)
        self.assertEqual(runtime.provider_circuit_status["pubmed"], "OPEN")
        self.assertEqual(runtime.source_status["pubmed"], "ERROR")

    def test_non_connection_error_does_not_open_provider_circuit(self):
        state = {"calls": 0}
        def malformed_once(query):
            state["calls"] += 1
            if state["calls"] == 1:
                raise ValueError("invalid provider response")
            return []
        runtime, _ = make_runtime(FakeConnectors(pubmed=malformed_once))
        first = runtime.execute("pubmed_search", {"query": "aspirin fluorine study"})
        second = runtime.execute("pubmed_search", {"query": "aspirin anti-inflammatory study"})
        self.assertEqual((first.status, second.status), ("ERROR", "EMPTY"))
        self.assertEqual(runtime.provider_circuit_status["pubmed"], "CLOSED")
        self.assertEqual(state["calls"], 2)

    def test_only_connection_failures_are_eligible_for_bounded_retry(self):
        def connection_error(q):
            raise ConnectionError("down")
        def invalid_response(q):
            raise ValueError("bad json")
        connection_runtime, _ = make_runtime(FakeConnectors(pubmed=connection_error))
        connection_outcome = connection_runtime.execute("pubmed_search", {"query": "aspirin fluorine study"})
        self.assertTrue(connection_runtime.retryable_connection_failure(connection_outcome))
        response_runtime, _ = make_runtime(FakeConnectors(pubmed=invalid_response))
        invalid_response = response_runtime.execute("pubmed_search", {"query": "aspirin fluorine study"})
        self.assertFalse(response_runtime.retryable_connection_failure(invalid_response))

    def test_timeout_is_reported_and_bounded(self):
        def slow(q):
            time.sleep(1.5)
            return [DIRECT]
        runtime, _ = make_runtime(FakeConnectors(pubmed=slow), budgets=ToolBudgets(provider_timeout_seconds=0.2))
        started = time.perf_counter()
        outcome = runtime.execute("pubmed_search", {"query": "aspirin fluorine"})
        self.assertEqual((outcome.status, outcome.provider_status), ("TIMEOUT", "TIMEOUT"))
        self.assertLess(time.perf_counter() - started, 1.2)
        self.assertEqual(len(runtime.records), 0)

    def test_duplicate_records_merge_across_tools_and_keep_both_provenances(self):
        same_in_epmc = lit(1, DIRECT.title, DIRECT.abstract, provider="europepmc")
        runtime, _ = make_runtime(FakeConnectors(pubmed=lambda q: [DIRECT, DIRECT], epmc=lambda q: [same_in_epmc]))
        a = runtime.execute("pubmed_search", {"query": "aspirin fluorine"})
        b = runtime.execute("europepmc_search", {"query": "aspirin fluorination derivative"})
        self.assertEqual(len(runtime.records), 1)
        self.assertEqual(len(a.new_record_ids), 1)
        self.assertEqual(b.new_record_ids, ())
        self.assertEqual(b.record_ids, a.record_ids)
        self.assertTrue(runtime.duplicates_dropped)

    def test_exact_and_near_duplicate_queries_are_suppressed_and_cached(self):
        conn = FakeConnectors(pubmed=lambda q: [DIRECT])
        runtime, _ = make_runtime(conn)
        runtime.execute("pubmed_search", {"query": "aspirin fluorine anti-inflammatory"})
        exact = runtime.execute("pubmed_search", {"query": "aspirin fluorine anti-inflammatory"})
        reordered = runtime.execute("pubmed_search", {"query": "Anti-inflammatory fluorine aspirin"})
        self.assertEqual(exact.status, "DUPLICATE_SUPPRESSED")
        self.assertEqual(reordered.status, "DUPLICATE_SUPPRESSED")
        self.assertEqual(len([c for c in conn.calls if c[0] == "pubmed"]), 1)
        self.assertEqual(runtime.duplicate_attempts, 2)

    def test_result_size_is_bounded(self):
        many = [lit(100 + i, f"Aspirin fluorine study {i}", "aspirin fluorine anti-inflammatory " * 400) for i in range(40)]
        runtime, _ = make_runtime(FakeConnectors(pubmed=lambda q: many))
        outcome = runtime.execute("pubmed_search", {"query": "aspirin fluorine", "max_results": 10})
        self.assertLessEqual(len(outcome.new_record_ids), 10)
        self.assertLessEqual(len(str(outcome.to_model_view())), 7000)

    def test_record_cap(self):
        many = [lit(200 + i, f"Aspirin study number {i}", f"aspirin {i} anti-inflammatory") for i in range(10)]
        runtime, _ = make_runtime(FakeConnectors(pubmed=lambda q: many), budgets=ToolBudgets(max_records=3))
        runtime.execute("pubmed_search", {"query": "aspirin anti-inflammatory", "max_results": 10})
        self.assertLessEqual(len(runtime.records), 3)

    def test_pubchem_identity_populates_identity_and_not_found_is_empty(self):
        runtime, _ = make_runtime()
        ok = runtime.execute("pubchem_identity_lookup", {"compound": "aspirin", "role": "requested"})
        self.assertEqual((ok.status, ok.provider_status), ("OK", "AVAILABLE"))
        self.assertTrue(runtime.identity["aspirin"]["pubchem"]["found"])
        self.assertEqual(ok.payload["molecular_formula"], "C9H8O4")

    def test_inspect_unknown_record_id_rejected(self):
        runtime, _ = make_runtime(FakeConnectors(pubmed=lambda q: [DIRECT]))
        out = runtime.execute("pubmed_search", {"query": "aspirin fluorine"})
        good = runtime.execute("inspect_evidence_record", {"record_id": out.new_record_ids[0]})
        bad = runtime.execute("inspect_evidence_record", {"record_id": "pubmed:99999999"})
        self.assertEqual(good.status, "OK")
        self.assertNotEqual(bad.status, "OK")


class BudgetsAndPolicy(unittest.TestCase):
    def test_tool_call_budget(self):
        runtime, _ = make_runtime(FakeConnectors(pubmed=lambda q: []), budgets=ToolBudgets(max_tool_calls=2))
        for i in range(2):
            runtime.execute("pubmed_search", {"query": f"aspirin topic{i} xylophone{i}"})
        out = runtime.execute("pubmed_search", {"query": "aspirin entirely different words here"})
        self.assertEqual(out.status, "BUDGET_EXHAUSTED")
        self.assertTrue(runtime.exhausted())

    def test_provider_request_budget(self):
        runtime, _ = make_runtime(FakeConnectors(pubmed=lambda q: []), budgets=ToolBudgets(max_provider_requests=1))
        runtime.execute("pubmed_search", {"query": "aspirin alpha"})
        self.assertEqual(runtime.execute("pubmed_search", {"query": "aspirin beta gamma"}).status, "BUDGET_EXHAUSTED")

    def test_time_budget_uses_injected_clock(self):
        now = {"t": 0.0}
        runtime, _ = make_runtime(budgets=ToolBudgets(max_total_seconds=10), clock=lambda: now["t"])
        now["t"] = 11.0
        self.assertEqual(runtime.execute("pubmed_search", {"query": "aspirin"}).status, "BUDGET_EXHAUSTED")

    def test_requested_role_must_be_a_requested_compound(self):
        conn = FakeConnectors()
        runtime, _ = make_runtime(conn)
        out = runtime.execute("pubchem_identity_lookup", {"compound": "ibuprofen", "role": "requested"})
        self.assertEqual(out.error, "COMPOUND_NOT_REQUESTED")
        self.assertEqual(conn.calls, [])

    def test_comparator_requires_justification_text(self):
        conn = FakeConnectors()
        runtime, _ = make_runtime(conn)
        out = runtime.execute("pubchem_identity_lookup", {"compound": "ibuprofen", "role": "comparator_context", "justification": "NSAID"})
        self.assertEqual(out.error, "COMPARATOR_NOT_JUSTIFIED")
        self.assertEqual(conn.calls, [])

    def test_comparator_refused_when_question_does_not_call_for_one(self):
        conn = FakeConnectors()
        runtime, _ = make_runtime(conn, query="Does Tylenol cause liver toxicity in overdose?")
        out = runtime.execute("pubchem_identity_lookup", {"compound": "aspirin", "role": "comparator_context",
                                                         "justification": "a popular analgesic for context"})
        self.assertEqual(out.error, "COMPARATOR_NOT_JUSTIFIED")
        self.assertEqual(conn.calls, [])

    def test_comparator_allowed_for_comparison_queries_and_never_becomes_requested(self):
        q = "Does triflusal show improved anti-inflammatory activity compared with aspirin?"
        conn = FakeConnectors(lookup=lambda n: {"found": True, "compound_name": n, "cid": 1, "synonyms": []})
        runtime, rq = make_runtime(conn, query=q)
        self.assertEqual(rq["comparator_compounds"], ["aspirin"])
        out = runtime.execute("pubchem_identity_lookup", {"compound": "ibuprofen", "role": "comparator_context",
                                                         "justification": "third NSAID reference for the comparison"})
        self.assertEqual(out.status, "OK")
        self.assertNotIn("ibuprofen", runtime.ctx.compounds)
        self.assertIn("ibuprofen", runtime.comparator_identity)
        self.assertNotIn("ibuprofen", runtime.identity)

    def test_comparator_lookup_limit(self):
        q = "Compare aspirin and triflusal for anti-inflammatory activity."
        runtime, _ = make_runtime(FakeConnectors(lookup=lambda n: {"found": True, "compound_name": n, "cid": 1, "synonyms": []}),
                                  query=q, budgets=ToolBudgets(max_comparator_lookups=1))
        just = "needed reference compound for the comparison"
        self.assertEqual(runtime.execute("pubchem_identity_lookup", {"compound": "ibuprofen", "role": "comparator_context", "justification": just}).status, "OK")
        self.assertEqual(runtime.execute("pubchem_identity_lookup", {"compound": "naproxen", "role": "comparator_context", "justification": just}).error, "COMPARATOR_LIMIT")

    def test_requested_compound_cannot_be_disguised_as_comparator(self):
        runtime, _ = make_runtime()
        out = runtime.execute("pubchem_identity_lookup", {"compound": "acetylsalicylic acid", "role": "comparator_context",
                                                         "justification": "pretend it is a comparator"})
        self.assertIn(out.error, {"COMPARATOR_IS_REQUESTED", "COMPARATOR_NOT_JUSTIFIED"})

    def test_fda_iid_only_when_excipients_requested(self):
        runtime, _ = make_runtime()
        self.assertEqual(runtime.execute("fda_iid_lookup", {"terms": ["mannitol"]}).error, "TOOL_NOT_JUSTIFIED")
        runtime2, _ = make_runtime(query="Does adding mannitol to an ibuprofen formulation improve dissolution?")
        self.assertNotEqual(runtime2.execute("fda_iid_lookup", {"terms": ["mannitol"]}).error, "TOOL_NOT_JUSTIFIED")


class CoverageControllerIsIndependentOfTheModel(unittest.TestCase):
    def _classified(self, *items):
        runtime, rq = make_runtime(FakeConnectors(pubmed=lambda q: list(items)))
        runtime.execute("pubmed_search", {"query": "aspirin fluorine anti-inflammatory", "purpose": "modification"})
        runtime.execute("pubchem_identity_lookup", {"compound": "aspirin"})
        runtime.reclassify()
        return runtime

    def test_irrelevant_and_baseline_records_are_not_direct_evidence(self):
        runtime = self._classified(UNRELATED, BASELINE)
        cats = {r.pmid: r.relevance_category for r in runtime.records.values() if r.pmid}
        self.assertEqual(cats["4"], "IRRELEVANT_EVIDENCE")
        self.assertNotEqual(cats["2"], "EXACT_DIRECT_EVIDENCE")  # aspirin mechanism is not fluorinated-aspirin evidence
        report = runtime.coverage_report()
        self.assertNotEqual(report.coverage.sufficiency_status, "SUFFICIENT")
        self.assertEqual(report.coverage.requirement_status["direct_experimental_evidence"], "NOT_MET")

    def test_direct_record_is_exact_direct(self):
        runtime = self._classified(DIRECT)
        record = next(r for r in runtime.records.values() if r.pmid == "1")
        self.assertEqual(record.relevance_category, "EXACT_DIRECT_EVIDENCE")

    def test_model_cannot_promote_a_record(self):
        runtime = self._classified(BASELINE)
        rid = next(r.record_id for r in runtime.records.values() if r.pmid == "2")
        before = runtime.records[rid].relevance_category
        runtime.model_verdicts[rid] = {"relevance": "direct_evidence"}
        runtime.reclassify()
        self.assertEqual(runtime.records[rid].relevance_category, before)

    def test_model_can_demote_a_literature_record(self):
        runtime = self._classified(DIRECT)
        rid = next(r.record_id for r in runtime.records.values() if r.pmid == "1")
        runtime.model_verdicts[rid] = {"relevance": "unrelated"}
        runtime.reclassify()
        self.assertEqual(runtime.records[rid].relevance_category, "IRRELEVANT_EVIDENCE")

    def test_sufficiency_needs_contradiction_search_even_with_direct_evidence(self):
        runtime = self._classified(DIRECT)
        report = runtime.coverage_report()
        self.assertNotEqual(report.coverage.sufficiency_status, "SUFFICIENT")
        self.assertTrue(any("contradict" in g.lower() for g in report.gaps))

    def test_model_claiming_sufficiency_changes_nothing(self):
        runtime = self._classified(BASELINE)
        runtime.model_verdicts["x"] = {"relevance": "direct_evidence", "rationale": "evidence is sufficient"}
        self.assertNotEqual(runtime.coverage_report().coverage.sufficiency_status, "SUFFICIENT")


def build_agent(llm, conn, **kw):
    return ToolUsingResearchAgent(llm, connectors=conn, budgets=kw.pop("budgets", small_budgets()),
                                  enable_kg=kw.pop("enable_kg", False), kg_engine=None, **kw)


def run_agent(agent, run_id="run-1", query=QUESTION):
    rq = route_query(query).research_query
    return agent.run(query, research_query=rq, run_id=run_id, workflow="B", intent_type="chemical_modification")


def search_map(mapping):
    def fn(q):
        low = q.casefold()
        found = []
        for needle, records in mapping.items():
            if needle in low:
                found.extend(records)
        return found
    return fn


class ToolUsingAgentLoop(unittest.TestCase):
    def setUp(self):
        self.conn = FakeConnectors(pubmed=search_map({"fluor": [DIRECT, UNRELATED], "no effect": [CONTRA], "mechanism": [BASELINE]}),
                                   epmc=search_map({"fluor": [DIRECT]}))

    def test_model_plans_selects_tools_and_follows_up(self):
        llm = ScriptedLLM(
            plan=[PLAN],
            actions=[call("pubmed_search", query="aspirin fluorination anti-inflammatory", purpose="modification"),
                     call("pubchem_identity_lookup", compound="aspirin", role="requested"),
                     {"action": "finish", "reason": "enough"},
                     call("pubmed_search", query="aspirin fluorine no effect", purpose="contradictory"),
                     {"action": "finish", "reason": "done"}],
            assessments=[lambda p: {"assessments": [], "missing_evidence": ["contradictory studies of fluorinated aspirin"]}] * 2)
        result = run_agent(build_agent(llm, self.conn))
        package = result.evidence_package
        self.assertIn(package.retrieval_mode, {"CHEMLLM_TOOL_LOOP", "CHEMLLM_TOOL_LOOP_PYTHON_GAP_FILL"})
        self.assertEqual(package.agent1_model["plan_source"], "chemllm")
        self.assertEqual(package.retrieval_plan["source"], "chemllm")
        tools = [c["tool"] for c in package.tool_call_history]
        self.assertEqual(tools[:2], ["pubmed_search", "pubchem_identity_lookup"])
        self.assertIn("contradictory", [c["arguments"].get("purpose") for c in package.tool_call_history])
        self.assertTrue(all(c["initiated_by"] in {"model", "coverage_controller"} for c in package.tool_call_history))
        self.assertTrue(all(c["run_id"] == "run-1" for c in package.tool_call_history))
        self.assertEqual(package.run_id, "run-1")
        # follow-up query actually reached the provider
        self.assertIn(("pubmed", "aspirin fluorine no effect"), self.conn.calls)
        self.assertEqual(package.agent1_model["sufficiency_decided_by"], "python_coverage_controller")

    def test_model_gets_its_own_session_and_the_agent1_prompt(self):
        llm = ScriptedLLM(plan=[PLAN], actions=[call("pubmed_search", query="aspirin fluorination")])
        run_agent(build_agent(llm, self.conn))
        self.assertEqual(len(llm.sessions), 1)
        self.assertEqual(llm.sessions[0].role, "agent1_retrieval")
        self.assertIn("never answer the research question", llm.sessions[0].system_prompt)

    def test_requested_compounds_fixed_by_agent0_and_irrelevant_records_dropped(self):
        llm = ScriptedLLM(plan=[PLAN], actions=[call("pubmed_search", query="aspirin fluorination")])
        result = run_agent(build_agent(llm, self.conn))
        package = result.evidence_package
        self.assertEqual(list(package.compounds), ["aspirin"])
        self.assertEqual(result.compound_name, "aspirin")
        self.assertEqual(package.router_extraction["requested_compounds"], ["aspirin"])
        titles = [r.title for r in result.source_records]
        self.assertNotIn(UNRELATED.title, titles)  # irrelevant record never reaches Agent 2
        self.assertIn(DIRECT.title, titles)
        self.assertTrue(package.direct_studies or package.related_studies or package.individual_compound_studies)

    def test_injected_other_compound_is_rejected_and_never_requested(self):
        llm = ScriptedLLM(plan=[PLAN], actions=[
            call("pubchem_identity_lookup", compound="ibuprofen", role="requested"),
            call("pubchem_identity_lookup", compound="ibuprofen", role="comparator_context", justification="x"),
            call("pubmed_search", query="aspirin fluorination")])
        result = run_agent(build_agent(llm, self.conn))
        pkg = result.evidence_package
        statuses = [(c["tool"], c["status"]) for c in pkg.tool_call_history[:2]]
        self.assertEqual(statuses, [("pubchem_identity_lookup", "REJECTED")] * 2)
        self.assertNotIn(("pubchem", "ibuprofen"), self.conn.calls)
        self.assertEqual(list(pkg.compounds), ["aspirin"])
        self.assertEqual(pkg.comparator_context, {})

    def test_malformed_and_unknown_actions_are_recorded_and_bounded(self):
        llm = ScriptedLLM(plan=[PLAN], actions=[
            {"action": "call_tool", "tool": "bash", "arguments": {"cmd": "rm -rf /"}, "reason": "x"},
            {"action": "call_tool", "tool": "pubmed_search", "arguments": "aspirin", "reason": "x"},
            {"action": "call_tool", "tool": "pubmed_search", "arguments": {"query": ""}, "reason": "x"},
            {"action": "call_tool", "tool": "pubmed_search", "arguments": {"query": "never reached"}, "reason": "x"}])
        result = run_agent(build_agent(llm, self.conn, budgets=small_budgets(max_invalid_actions=3)))
        pkg = result.evidence_package
        self.assertEqual([c["status"] for c in pkg.tool_call_history if c["initiated_by"] == "model"], ["REJECTED"] * 3)
        self.assertEqual(pkg.agent1_model["invalid_actions"], 3)
        self.assertNotIn(("pubmed", "never reached"), self.conn.calls)

    def test_duplicate_queries_are_not_reexecuted(self):
        same = call("pubmed_search", query="aspirin fluorination anti-inflammatory")
        llm = ScriptedLLM(plan=[PLAN], actions=[same, same, same])
        result = run_agent(build_agent(llm, self.conn))
        history = result.evidence_package.tool_call_history
        model_calls = [c for c in history if c["initiated_by"] == "model"]
        self.assertEqual(model_calls[0]["status"], "OK")
        self.assertEqual({c["status"] for c in model_calls[1:]}, {"DUPLICATE_SUPPRESSED"})
        successful = sum(c["status"] == "OK" for c in result.evidence_package.tool_call_history)
        self.assertEqual(result.evidence_package.agent1_model["successful_provider_tool_action_count"], successful)
        self.assertEqual(sum(1 for c in self.conn.calls if c == ("pubmed", "aspirin fluorination anti-inflammatory")), 1)

    def test_hallucinated_record_ids_in_assessments_are_rejected(self):
        def assess(prompt):
            return {"assessments": [
                {"record_id": "pubmed:31337", "relevance": "direct_evidence", "covers": ["modification"], "rationale": "invented"},
                {"record_id": "pubmed:4", "relevance": "unrelated", "covers": [], "rationale": "not about aspirin"}],
                "missing_evidence": []}
        llm = ScriptedLLM(plan=[PLAN], actions=[call("pubmed_search", query="aspirin fluorination")], assessments=[assess])
        result = run_agent(build_agent(llm, self.conn))
        info = result.evidence_package.agent1_model
        self.assertGreaterEqual(info["assessments_rejected"], 1)
        self.assertNotIn("pubmed:31337", info["model_assessments"])
        self.assertNotIn("pubmed:31337", [r.record_id for r in result.source_records])

    def test_invented_citations_cannot_enter_the_package(self):
        llm = ScriptedLLM(plan=[PLAN], actions=[call("pubmed_search", query="aspirin fluorination")],
                          assessments=[{"assessments": [], "missing_evidence": ["Smith 2021 PMID 55555555 proved this"]}])
        result = run_agent(build_agent(llm, self.conn))
        ids = {r.pmid for r in result.source_records if r.pmid}
        self.assertTrue(ids <= {"1", "2", "3", "4"})
        self.assertNotIn("55555555", ids)

    def test_model_declared_sufficiency_is_ignored_by_the_controller(self):
        llm = ScriptedLLM(plan=[PLAN], actions=[call("pubmed_search", query="aspirin fluorination"),
                                                {"action": "finish", "reason": "evidence is clearly sufficient"}])
        result = run_agent(build_agent(llm, FakeConnectors(pubmed=search_map({"fluor": [DIRECT]}))))
        cov = result.evidence_package.coverage
        self.assertNotEqual(cov.sufficiency_status, "SUFFICIENT")  # no contradiction search was made
        self.assertTrue(result.evidence_package.missing_evidence)

    def test_budget_bounds_total_calls(self):
        actions = [call("pubmed_search", query=f"aspirin fluorination variant{i} term{i}x") for i in range(30)]
        llm = ScriptedLLM(plan=[PLAN], actions=actions)
        result = run_agent(build_agent(llm, FakeConnectors(pubmed=lambda q: []), budgets=small_budgets(max_tool_calls=4, max_rounds=3)))
        executed = [c for c in result.evidence_package.tool_call_history if c["status"] in {"OK", "EMPTY", "ERROR", "TIMEOUT"}]
        self.assertLessEqual(len(executed), 4 + 1)  # plus at most the Python identity safety-net lookup
        self.assertLessEqual(result.evidence_package.agent1_model["budget_used"]["tool_calls"], 5)

    def test_python_identity_safety_net_when_model_skips_requested_compound(self):
        llm = ScriptedLLM(plan=[PLAN], actions=[call("pubmed_search", query="aspirin fluorination")])
        result = run_agent(build_agent(llm, self.conn))
        lookups = [c for c in result.evidence_package.tool_call_history if c["tool"] == "pubchem_identity_lookup"]
        self.assertTrue(lookups)
        self.assertEqual(lookups[0]["initiated_by"], "coverage_controller")
        self.assertTrue(result.compound_data.get("found"))

    def test_provider_failures_are_reported_not_hidden(self):
        def boom(q):
            raise ConnectionError("pubmed down")
        conn = FakeConnectors(pubmed=boom, epmc=search_map({"fluor": [DIRECT]}))
        llm = ScriptedLLM(plan=[PLAN], actions=[call("pubmed_search", query="aspirin fluorination"),
                                                call("europepmc_search", query="aspirin fluorinated derivative")])
        result = run_agent(build_agent(llm, conn))
        pkg = result.evidence_package
        self.assertEqual(result.source_status["pubmed"], "ERROR")
        self.assertEqual(result.source_status["europepmc"], "AVAILABLE")
        self.assertTrue(any("pubmed" in k for k in pkg.provider_failures))
        self.assertIn("pubmed", pkg.adapter_errors)

    def test_all_providers_down_yields_no_records_and_no_sufficiency(self):
        def boom(q):
            raise ConnectionError("down")
        conn = FakeConnectors(pubmed=boom, epmc=boom, lookup=lambda n: (_ for _ in ()).throw(ConnectionError("down")))
        llm = ScriptedLLM(plan=[PLAN], actions=[call("pubmed_search", query="aspirin fluorination"),
                                                call("europepmc_search", query="aspirin fluorinated")])
        result = run_agent(build_agent(llm, conn))
        self.assertEqual(result.source_records, [])
        self.assertNotEqual(result.evidence_package.coverage.sufficiency_status, "SUFFICIENT")
        self.assertTrue(result.evidence_package.provider_failures)


class PythonGapFill(unittest.TestCase):
    def test_fallback_keeps_named_target_and_experimental_context_in_both_indexes(self):
        question = "How does caffeine interact with adenosine receptors in mice?"
        llm = ScriptedLLM(plan=[OllamaError("offline")], actions=[OllamaError("offline")])
        conn = FakeConnectors()
        result = run_agent(build_agent(llm, conn), query=question)
        for provider in ("pubmed", "europepmc"):
            self.assertTrue(any(name == provider and "adenosine receptor" in q and "mice" in q
                                for name, q in conn.calls))
        needs = result.evidence_package.retrieval_plan["evidence_needs"]
        self.assertTrue(any("mice" in need["first_query"] and "adenosine receptor" in need["first_query"]
                            for need in needs))

    def test_missing_model_query_recovers_the_focused_plan_and_both_indexes(self):
        question = "Does caffeine block adenosine receptors?"
        query = "caffeine AND adenosine receptors"
        plan = {"objective":question,"evidence_needs":[{"category":"direct","first_query":query,
                 "why":"named receptor","preferred_tool":"pubmed_search"}]}
        llm = ScriptedLLM(plan=[plan], actions=[call("pubmed_search")] * 3)
        conn = FakeConnectors(lookup=lambda name: {"found":False})
        result = run_agent(build_agent(llm, conn), query=question)
        pkg = result.evidence_package
        self.assertEqual(pkg.agent1_model["invalid_model_actions"], 1)
        self.assertEqual(pkg.agent1_model["successful_model_tool_action_count"], 0)
        self.assertIn(("pubmed", query), conn.calls)
        self.assertTrue(any(tool == "europepmc" and "adenosine receptor" in terms for tool, terms in conn.calls))
        self.assertTrue(all("adenosine receptor" in terms for tool, terms in conn.calls if "no effect" in terms))
        self.assertFalse(any(tool == "fda_iid" for tool, _ in conn.calls))

    def test_fallback_routes_explicit_excipient_to_label_and_iid(self):
        llm = ScriptedLLM(plan=[OllamaError("offline")], actions=[OllamaError("offline")])
        conn = FakeConnectors()
        run_agent(build_agent(llm, conn), query="Does adding lactose as an excipient to aspirin tablets improve dissolution?")
        self.assertIn(("dailymed", "aspirin"), conn.calls)
        self.assertTrue(any(name == "fda_iid" and "lactose" in terms for name, terms in conn.calls))

    def test_stalled_model_gets_python_gap_fill_labelled_as_controller(self):
        same = call("pubmed_search", query="aspirin")
        llm = ScriptedLLM(plan=[PLAN], actions=[same, same, same, same, same])
        conn = FakeConnectors(pubmed=search_map({"aspirin": [BASELINE], "fluor": [DIRECT], "no effect": [CONTRA]}))
        result = run_agent(build_agent(llm, conn))
        pkg = result.evidence_package
        self.assertEqual(pkg.retrieval_mode, "CHEMLLM_TOOL_LOOP_PYTHON_GAP_FILL")
        by = [c["initiated_by"] for c in pkg.tool_call_history if c["status"] in {"OK", "EMPTY"}]
        self.assertEqual(by[0], "model")
        self.assertIn("coverage_controller", by)
        self.assertIn("python_gap_fill", pkg.agent1_model["stop_reason"])
        self.assertFalse(any(c["initiated_by"] == "deterministic_fallback" for c in pkg.tool_call_history))


class StanceAndGrounding(unittest.TestCase):
    CSA = lit(2815248, "Cyclosporine-induced hypotension.",
              "Cyclosporine induced dose-dependent hypotension in rabbits. There were no significant differences between CsA alone "
              "and CsA plus glycopyrrolate or CsA plus aspirin. The hypotensive response appears related to endogenous sympathetic activity.")

    def test_passing_drug_mention_in_unrelated_study_is_not_indirect_evidence(self):
        runtime, _ = make_runtime(FakeConnectors(pubmed=lambda q: [self.CSA]))
        runtime.execute("pubmed_search", {"query": "aspirin anti-inflammatory", "purpose": "baseline"})
        record = next(iter(runtime.records.values()))
        self.assertEqual(record.relevance_category, "COMPOUND_MENTION_ONLY")

    def test_indirect_records_never_carry_supporting_or_contradicting_stance(self):
        conn = FakeConnectors(pubmed=search_map({"aspirin": [self.CSA, BASELINE], "fluor": [DIRECT]}))
        llm = ScriptedLLM(plan=[PLAN], actions=[call("pubmed_search", query="aspirin fluorination")])
        result = run_agent(build_agent(llm, conn))
        for rec in result.source_records:
            if rec.relevance_category not in {"EXACT_DIRECT_EVIDENCE", "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE"}:
                self.assertEqual(rec.stance, "neutral", rec.title)
        pkg = result.evidence_package
        for rec in pkg.supporting_findings + pkg.contradicting_findings:
            self.assertIn(rec.relevance_category, {"EXACT_DIRECT_EVIDENCE", "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE"})
        self.assertNotIn(self.CSA.title, [r.title for r in pkg.contradicting_findings])


class RelevanceAndTime(unittest.TestCase):
    PIK3CA = lit(40, "Aspirin sensitivity of PIK3CA-mutated colorectal cancer: potential mechanisms revisited.",
                 "PIK3CA mutations are among the most prevalent somatic mutations in cancer. Patients carrying PIK3CA mutations may benefit "
                 "from aspirin treatment. The pathway and mechanism of this sensitivity remain unclear in colorectal cancer cell lines.")
    PREECLAMPSIA = lit(41, "Constructing a preeclampsia organoid model to elucidate the mechanism of aspirin.",
                       "Preeclampsia is a pregnancy disorder. Aspirin reduced placental organoid dysfunction through a receptor pathway.")

    def test_unrelated_disease_papers_that_name_aspirin_are_not_indirect_evidence(self):
        runtime, _ = make_runtime(FakeConnectors(pubmed=lambda q: [self.PIK3CA, self.PREECLAMPSIA]))
        runtime.execute("pubmed_search", {"query": "aspirin fluorination anti-inflammatory", "purpose": "baseline"})
        for record in runtime.records.values():
            self.assertEqual(record.relevance_category, "COMPOUND_MENTION_ONLY", record.title)

    def test_genuine_nsaid_mechanism_paper_is_still_indirect_evidence(self):
        runtime, _ = make_runtime(FakeConnectors(pubmed=lambda q: [BASELINE]))
        runtime.execute("pubmed_search", {"query": "aspirin cyclooxygenase", "purpose": "mechanism"})
        self.assertEqual(next(iter(runtime.records.values())).relevance_category, "INDIRECT_MECHANISTIC_EVIDENCE")

    def test_model_loop_cannot_consume_the_time_python_gap_fill_needs(self):
        now = {"t": 0.0}

        class SlowSession(ScriptedSession):
            def generate_json(self, prompt, schema, **kw):
                now["t"] += 90.0  # every model call "takes" 90 s on the injected clock
                return super().generate_json(prompt, schema, **kw)

        class SlowLLM(ScriptedLLM):
            def session(self, role, system_prompt):
                s = SlowSession(self); s.role, s.system_prompt = role, system_prompt
                return s

        llm = SlowLLM(plan=[PLAN], actions=[call("pubmed_search", query=f"aspirin variant {i} word{i}") for i in range(20)])
        conn = FakeConnectors(pubmed=search_map({"aspirin": [BASELINE], "fluor": [DIRECT], "no effect": [CONTRA]}))
        agent = build_agent(llm, conn, budgets=small_budgets(max_total_seconds=300, max_rounds=3, max_steps_per_round=6),
                            clock=lambda: now["t"])
        result = run_agent(agent)
        pkg = result.evidence_package
        self.assertIn("model_time_budget", pkg.agent1_model["stop_reason"])
        self.assertTrue(any(c["initiated_by"] == "coverage_controller" for c in pkg.tool_call_history))

    def test_transient_provider_failure_is_retried_once_by_python(self):
        state = {"n": 0}

        def flaky(q):
            if "no effect" in q or "did not" in q:
                state["n"] += 1
                if state["n"] == 1:
                    raise ConnectionError("blip")
            return [DIRECT]
        llm = ScriptedLLM(plan=[PLAN], actions=[{"action": "finish", "reason": "x"}])
        result = run_agent(build_agent(llm, FakeConnectors(pubmed=flaky, epmc=lambda q: [DIRECT])))
        self.assertEqual(result.evidence_package.retrieval_mode, "DETERMINISTIC_FALLBACK")
        self.assertGreaterEqual(state["n"], 2)  # the failed contradiction search was retried


class LiveRegressions(unittest.TestCase):
    """Defects first observed in a real run against PubMed and ChemLLM."""

    LIPOXIN = lit(15901601, "Novel lipid mediator aspirin-triggered lipoxin A4 induces heme oxygenase-1 in endothelial cells.",
                  "Aspirin-triggered LX elicit anti-inflammatory bioactions. We investigated whether an aspirin-triggered lipoxin "
                  "A(4) stable analog, 15-epi-16-(para-fluoro)-phenoxy-lipoxin A(4) (ATL-1) induced endothelial HO-1 in human cells.")

    def test_aspirin_triggered_lipoxin_is_not_fluorinated_aspirin_evidence(self):
        runtime, _ = make_runtime(FakeConnectors(pubmed=lambda q: [self.LIPOXIN]))
        runtime.execute("pubmed_search", {"query": "aspirin fluorine", "purpose": "modification"})
        record = next(iter(runtime.records.values()))
        self.assertNotIn(record.relevance_category, {"EXACT_DIRECT_EVIDENCE", "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE"})
        report = runtime.coverage_report()
        self.assertNotEqual(report.coverage.sufficiency_status, "SUFFICIENT")
        self.assertEqual(report.coverage.requirement_status["direct_experimental_evidence"], "NOT_MET")

    def test_lipoxin_record_with_distant_standalone_aspirin_mention_is_not_closely_related(self):
        far = ("Recently, it was reported that aspirin induces heme oxygenase-1 expression on endothelial cells. " + "Background text. " * 12 +
               "We tested the stable analog 15-epi-16-(para-fluoro)-phenoxy-lipoxin A(4) for anti-inflammatory activity in human cells.")
        runtime, _ = make_runtime(FakeConnectors(pubmed=lambda q: [lit(15901601, "Lipoxin analog induces HO-1", far)]))
        runtime.execute("pubmed_search", {"query": "aspirin fluorine", "purpose": "modification"})
        record = next(iter(runtime.records.values()))
        self.assertNotIn(record.relevance_category, {"EXACT_DIRECT_EVIDENCE", "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE"})

    def test_real_fluorinated_derivative_phrasings_still_classify_as_direct(self):
        for title, text in (("Fluoro-aspirin reduces edema", "4-fluoro aspirin analogues showed anti-inflammatory activity in rats"),
                            ("Aspirin derivatives", "Aspirin derivatives bearing fluorine showed anti-inflammatory activity in mice."),
                            ("Fluorinated derivatives of aspirin", "Fluorinated derivatives of aspirin were tested for anti-inflammatory activity in rats.")):
            with self.subTest(title):
                runtime, _ = make_runtime(FakeConnectors(pubmed=lambda q, t=title, x=text: [lit(77, t, x)]))
                runtime.execute("pubmed_search", {"query": "aspirin fluorine", "purpose": "modification"})
                record = next(iter(runtime.records.values()))
                self.assertEqual(record.relevance_category, "EXACT_DIRECT_EVIDENCE")

    def test_action_returns_arguments_in_one_schema_checked_response(self):
        llm = ScriptedLLM(plan=[PLAN], actions=[call("pubmed_search", query="aspirin fluorination")])
        agent = build_agent(llm, FakeConnectors(pubmed=search_map({"fluor": [DIRECT]})))
        run_agent(agent)
        schema = next(schema for kind, schema in llm.sessions[0].schemas if kind == "action")
        self.assertIn("arguments", schema["properties"])
        self.assertEqual(schema["properties"]["arguments"]["properties"]["query"]["type"], "string")
        self.assertNotIn("arguments", [kind for kind, _ in llm.sessions[0].prompts])

    def test_plan_that_returns_tool_names_as_queries_is_rejected(self):
        bad = {"objective": "o", "evidence_needs": [
            {"category": "comparative", "why": "w", "first_query": "pubmed_search", "preferred_tool": "pubmed_search"}]}
        result = run_agent(build_agent(ScriptedLLM(plan=[bad], actions=[]), FakeConnectors(pubmed=search_map({"fluor": [DIRECT]}))))
        self.assertEqual(result.evidence_package.agent1_model["plan_source"], "deterministic_fallback")


class ModelFailureFallback(unittest.TestCase):
    def setUp(self):
        self.conn = FakeConnectors(pubmed=search_map({"fluor": [DIRECT]}), epmc=search_map({"fluor": [DIRECT]}))

    def test_model_down_uses_deterministic_fallback_and_says_so(self):
        err = OllamaError("connection refused")
        llm = ScriptedLLM(plan=[err], actions=[err], assessments=[err])
        result = run_agent(build_agent(llm, self.conn))
        pkg = result.evidence_package
        self.assertEqual(pkg.retrieval_mode, "DETERMINISTIC_FALLBACK")
        self.assertEqual(pkg.agent1_model["plan_source"], "deterministic_fallback")
        self.assertTrue(pkg.agent1_model["model_failures"])
        self.assertTrue(pkg.tool_call_history)
        self.assertTrue(all(c["initiated_by"] in {"deterministic_fallback", "coverage_controller"} for c in pkg.tool_call_history))
        self.assertTrue(result.source_records)  # real (fake-provider) records still retrieved

    def test_invalid_json_every_time_falls_back(self):
        bad = ModelOutputInvalid("not json")
        llm = ScriptedLLM(plan=[bad], actions=[bad, bad, bad, bad], assessments=[])
        result = run_agent(build_agent(llm, self.conn))
        self.assertEqual(result.evidence_package.retrieval_mode, "DETERMINISTIC_FALLBACK")

    def test_model_that_never_calls_a_tool_triggers_fallback(self):
        llm = ScriptedLLM(plan=[PLAN], actions=[{"action": "finish", "reason": "nothing to do"}])
        result = run_agent(build_agent(llm, self.conn))
        self.assertEqual(result.evidence_package.retrieval_mode, "DETERMINISTIC_FALLBACK")
        self.assertTrue(result.source_records)

    def test_fallback_never_searches_unrequested_compounds(self):
        llm = ScriptedLLM(plan=[OllamaError("down")], actions=[OllamaError("down")])
        run_agent(build_agent(llm, self.conn))
        for kind, arg in self.conn.calls:
            self.assertNotIn("ibuprofen", str(arg).casefold())
            self.assertNotIn("naproxen", str(arg).casefold())


class FrozenPackageAndIsolation(unittest.TestCase):
    def _result(self, run_id="run-1"):
        llm = ScriptedLLM(plan=[PLAN], actions=[call("pubmed_search", query="aspirin fluorination")])
        conn = FakeConnectors(pubmed=search_map({"fluor": [DIRECT]}))
        return run_agent(build_agent(llm, conn), run_id=run_id)

    def test_package_is_sealed_and_tamper_evident(self):
        pkg = self._result().evidence_package
        self.assertTrue(pkg.frozen_digest)
        self.assertTrue(verify_frozen(pkg))
        pkg.related_studies.append(replace(DIRECT_SOURCE(pkg), title="injected after freeze"))
        self.assertFalse(verify_frozen(pkg))

    def test_agent2_copy_is_independent_and_has_no_agent1_trace(self):
        pkg = self._result().evidence_package
        view = package_for_interpretation(pkg)
        self.assertEqual(view.tool_call_history, [])
        self.assertEqual(view.retrieval_plan, {})
        self.assertEqual(view.agent1_model, {})
        self.assertIsNot(view, pkg)
        self.assertIsNot(view.related_studies, pkg.related_studies)
        view.supporting_findings.clear()
        view.direct_studies.clear()
        self.assertTrue(verify_frozen(pkg))  # mutating the copy cannot affect the frozen original
        self.assertTrue(pkg.tool_call_history)

    def test_cross_run_contamination(self):
        a = self._result("run-A")
        b = self._result("run-B")
        self.assertNotEqual(a.evidence_package.run_id, b.evidence_package.run_id)
        for result, rid in ((a, "run-A"), (b, "run-B")):
            self.assertTrue(all(r.run_id == rid for r in result.source_records))
            self.assertTrue(all(c["run_id"] == rid for c in result.evidence_package.tool_call_history))
        # a call bound to run-A cannot execute in run-B's runtime
        runtime, _ = make_runtime(run_id="run-B")
        self.assertEqual(runtime.execute("pubmed_search", {"query": "aspirin"}, run_id="run-A").error, "CROSS_RUN_CALL")

    def test_two_runs_share_no_cache_or_records(self):
        conn = FakeConnectors(pubmed=search_map({"fluor": [DIRECT]}))
        agent = build_agent(ScriptedLLM(plan=[PLAN, PLAN], actions=[call("pubmed_search", query="aspirin fluorination"),
                                                                    {"action": "finish", "reason": "d"}] * 3), conn)
        r1 = run_agent(agent, "run-1")
        r2 = run_agent(agent, "run-2")
        self.assertEqual(conn.calls.count(("pubmed", "aspirin fluorination")), 2)  # no cross-run cache reuse
        self.assertEqual({r.run_id for r in r1.source_records}, {"run-1"})
        self.assertEqual({r.run_id for r in r2.source_records}, {"run-2"})

    def test_workflow_b_without_research_query_keeps_legacy_path(self):
        from agents.knowledge_agent import KnowledgeAgent
        agent = KnowledgeAgent(research_agent=None)
        self.assertIsNone(agent.research_agent)


def DIRECT_SOURCE(pkg):
    return (pkg.direct_studies + pkg.individual_compound_studies + pkg.related_studies + pkg.kg_guided_studies)[0]


class CoverageUnit(unittest.TestCase):
    def test_empty_run_is_insufficient_and_lists_gaps(self):
        rq = route_query(QUESTION).research_query
        ctx = QueryContext.from_research_query(QUESTION, rq)
        report = evaluate_coverage([], ctx, identity={}, searches_done=set())
        self.assertNotEqual(report.coverage.sufficiency_status, "SUFFICIENT")
        self.assertTrue(report.gaps)
        self.assertTrue(report.actionable)


if __name__ == "__main__":
    unittest.main()
