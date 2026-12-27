"""Offline contracts for named-trial retrieval. All example passages are test fixtures."""
from dataclasses import asdict, replace
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agents.agent0_router import route_query
from agents.agent1_coverage import QueryContext, classify_record, evaluate_coverage
from agents.agent1_research_agent import ToolUsingResearchAgent, _PLAN_SCHEMA
from agents.agent1_tools import ToolRuntime
from agents.chemistry_pharmacology_agent import ChemistryPharmacologyAgent
from agents.judge_scoring import evidence_eligibility, audit_items, query_scope
from agents.literature_verification_agent import LiteratureVerificationAgent, LiteratureRecord
from agents.model_runtime import ChemLLMRuntime, ModelOutputInvalid
from agents.retrieval.trial_focus import trial_focus
from ui.report import _safe_items
from ui.source_display import source_link, references, plain_passage


ORIGINAL = ("The ASPREE randomized clinical trial reported a higher\nincidence of major hemorrhage among older adults\n"
            "receiving aspirin compared with placebo.\n\nVerify this hypothesis using the original published\nclinical trial findings.")
PARAPHRASE = "In ASPREE, did older adults taking aspirin have a higher rate of major bleeding than those taking placebo?"
QUESTION = "In DEMOTEST, did aspirin have a higher rate of example events among older adults than placebo?"
SENTENCE = "The example events rate was higher for aspirin than placebo (group A vs. group B)."
ABSTRACT = ("METHODS: Older adults in DEMOTEST were randomly assigned to aspirin or placebo. "
            + "Example trial context. " * 70 + "RESULTS: " + SENTENCE)


def context(question=QUESTION):
    return QueryContext.from_research_query(question, route_query(question).research_query)


def paper(abstract=ABSTRACT):
    return LiteratureRecord("PubMed", "Example trial report", [], "", "", "", "fixture-id", "",
                            abstract, "https://example.test/", None, None)


def fixture_record():
    rt = ToolRuntime(run_id="offline", ctx=context(), connectors=Mock(), enable_kg=False)
    rec = rt._literature_records([paper()], "pubmed", None, 1)[0]
    rt._register(rec, tool="pubmed_search", sequence=1, args={"purpose": "comparative"})
    rt.reclassify()
    return rt.final_records()[0]


@pytest.mark.parametrize("question, event", [(ORIGINAL, "major hemorrhage"), (PARAPHRASE, "major bleeding"),
                                              (QUESTION, "example events")])
def test_trial_comparison_is_neither_ambiguous_nor_a_second_drug(question, event):
    r = route_query(question)
    assert (r.workflow, r.intent_type, r.is_ambiguous) == ("B", "HYPOTHESIS_TEST", False)
    assert r.compounds == ["aspirin"] and r.comparator == "placebo"
    assert r.proposed_effects == [event]
    assert "older adults" in r.experimental_context
    assert r.research_query["evidence_requirements"]["needs_comparator_evidence"]
    assert not r.research_query["evidence_requirements"]["needs_mechanism_context"]
    assert all(question[s["start"]:s["end"]] == s["text"] for s in r.research_query["spans"])
    ctx = context(question)
    plan = ToolUsingResearchAgent._deterministic_plan(ctx)
    for need in plan["evidence_needs"]:
        if need["preferred_tool"].endswith("_search"):
            assert ctx.trial.matches(need["first_query"], ctx.compounds)
    for query in [*ToolUsingResearchAgent._trial_queries(ctx), LiteratureVerificationAgent._query(question, "aspirin"),
                  LiteratureVerificationAgent._counter_query(question, "aspirin", ())]:
        assert ctx.trial.matches(query, ctx.compounds)
        assert len(query) <= 300


def test_unscoped_model_action_never_reaches_provider():
    provider = Mock()
    rt = ToolRuntime(run_id="offline", ctx=context(ORIGINAL), connectors=provider)
    for query in ("aspirin", "ASPREE", "ASPREE aspirin placebo", "ASPREE aspirin major bleeding"):
        result = rt.execute("pubmed_search", {"query": query})
        assert result.error == "TRIAL_SCOPE_MISSING"
    provider.pubmed_search.assert_not_called()


@pytest.mark.parametrize("title, text", [
    ("A systematic review", ABSTRACT), ("A substudy", ABSTRACT),
    ("Report", ABSTRACT.replace("DEMOTEST", "OTHER")),
    ("Report", ABSTRACT.replace("randomly assigned", "invited")),
    ("Report", ABSTRACT.replace("Older adults", "Children")),
    ("Report", ABSTRACT.replace("RESULTS:", "OBJECTIVE:")),
    ("Report", ABSTRACT.replace(SENTENCE, "Aspirin and placebo groups had different rates of unrelated events.")),
    ("Report", ABSTRACT.replace("than placebo", "than control")),
    ("Report", ABSTRACT.split(" vs.")[0] + " vs."),
])
def test_secondary_and_unrelated_text_cannot_fill_trial_coverage(title, text):
    ctx = context()
    rec = replace(fixture_record(), title=title, content=text)
    category = classify_record(rec, ctx)
    assert category == "COMPOUND_MENTION_ONLY"
    cov = evaluate_coverage([replace(rec, relevance_category=category)], ctx, searches_done=["contradictory"]).coverage
    assert not cov.direct_evidence_found and cov.sufficiency_status != "SUFFICIENT"
    assert cov.requirement_status["mechanistic_context"] == "NOT_APPLICABLE"


def test_complete_finding_survives_long_abstract_and_abbreviation():
    record = fixture_record()
    assert record.content.index(SENTENCE) > 1200
    assert record.relevance_category == "EXACT_DIRECT_EVIDENCE"
    assert record.stance == "neutral"
    assert record.study_type and record.experimental_model
    assert classify_record(replace(record, pmid=None), context()) != "EXACT_DIRECT_EVIDENCE"
    assert context().trial.finding(record.title, record.content, ["aspirin"]) == SENTENCE
    assert SENTENCE in ChemistryPharmacologyAgent._reported_finding_sentences(record.content)
    assert "example events" in evaluate_coverage([record], context()).coverage.endpoints_covered


def test_random_assignment_is_study_design_evidence_when_present_in_the_cited_text():
    record = fixture_record()
    claim = {"text": SENTENCE, "evidence_ids": ["e1"], "experimental_context": "Not specified"}
    scope = route_query(QUESTION).research_query
    source = dict(asdict(record), experimental_model="", study_type="")
    assessment = evidence_eligibility(question=QUESTION, claim=claim, record=source, router_scope=scope)
    assert assessment["experimental_context_aligned"] is None
    for phrase, expected in [("randomly assigned", "PASS"), ("invited", "PARTIAL")]:
        row = {**source, "content": source["content"].replace("randomly assigned", phrase)}
        items = audit_items(claims=[claim], registry={"e1": row},
                            scored={"c": {"grounded_ids": ["e1"], "outcome": "INSUFFICIENT_EVIDENCE"}},
                            scope=query_scope(QUESTION, scope))
        assert next(i for i in items if i["audit_item"] == "study_type")["status"] == expected


def test_trial_plan_choices_are_bound_to_the_requested_outcome():
    ctx = context()
    agent = ToolUsingResearchAgent(Mock())
    rt = ToolRuntime(run_id="fixture", ctx=ctx, connectors=Mock())
    session = Mock()
    session.generate_json.return_value = {"objective": "search", "evidence_needs": [{
        "category": "direct", "preferred_tool": "pubmed_search", "first_query": "aspirin"}]}
    log = SimpleNamespace(calls=0)
    with pytest.raises(ModelOutputInvalid, match="no valid evidence needs"):
        agent._plan(session, rt, QUESTION, log)
    fields = session.generate_json.call_args.args[1]["properties"]["evidence_needs"]["items"]["properties"]
    assert all(ctx.trial.matches(q, ctx.compounds) for q in fields["first_query"]["enum"])
    assert "enum" not in _PLAN_SCHEMA["properties"]["evidence_needs"]["items"]["properties"]["first_query"]


def test_agent2_quotes_result_and_rejects_wrong_outcome_even_when_verbatim():
    record = fixture_record()
    client = Mock()
    wrong = "Aspirin and placebo groups had different rates of unrelated events."
    def answer(text):
        item = {"text": text, "evidence_refs": ["E1"], "claim_type": "finding",
                "uncertainty": "", "requires_verification": True}
        return SimpleNamespace(content=json.dumps({"claims": [item], "summary": text}), raw={}, model="fixture")
    client.chat.side_effect = [answer(wrong), answer(SENTENCE)]
    ev = dict(asdict(record), evidence_id=record.record_id, text=record.content + " " + wrong)
    result = ChemistryPharmacologyAgent(client).interpret(QUESTION, [ev], compound_name="aspirin")
    assert client.chat.call_count == 2
    assert result.claims[0]["text"] == SENTENCE and result.claims[0]["requires_verification"]
    assert result.structured_summary["evidence_basis"][0]["excerpt"] == SENTENCE
    assert wrong not in result.answer
    assert evidence_eligibility(question=QUESTION, claim=result.claims[0], record=ev,
                                router_scope=route_query(QUESTION).research_query)["status"] == "DIRECT_ELIGIBLE"


def test_verification_filters_secondary_records_and_keeps_trial_scope_in_claim_search():
    agent = LiteratureVerificationAgent()
    agent._search_pubmed = Mock(return_value=[paper(), replace(paper(), pmid="other", title="Secondary analysis")])
    agent._search_europe_pmc = Mock(return_value=[])
    checked = agent.verify([{"claim_id": "c", "text": SENTENCE}], compound_name="aspirin", original_hypothesis=QUESTION)
    assert checked.claim_path_status == "CLAIM_VERIFICATION_COMPLETED"
    assert len(checked.original_hypothesis_search.rejected_records) == 1
    assert len(checked.claims[0].records) == 1
    for fn in (agent._search_pubmed, agent._search_europe_pmc):
        assert len(fn.call_args_list) >= 4
        assert all(trial_focus(QUESTION).matches(c.args[0], ["aspirin"]) for c in fn.call_args_list)
    assert not agent._is_claim_relevant("Aspirin changed memory compared with placebo.", QUESTION, "aspirin")


def test_malformed_model_completion_is_logged_even_if_json_parses():
    client = Mock()
    client.chat.return_value = SimpleNamespace(content="{}", raw={"done_reason": "length", "eval_count": 320})
    session = ChemLLMRuntime(client).session("agent1_retrieval", "offline")
    with pytest.raises(ModelOutputInvalid, match="truncated"):
        session.generate_json("offline", {"type": "object"})
    assert session.call_metrics[0]["output_tokens"] == 320


def test_display_preserves_input_and_merges_identifiers_across_paths():
    missing = ["saved"]
    _safe_items(missing, "missing_information").append("new")
    assert missing == ["saved"]
    record = {"pmid": "30221597", "title": "Title"}
    merged = references([("retrieval", [record]), ("verification", [dict(record)])])
    assert merged == [(record, ["retrieval", "verification"])]
    assert "https://pubmed.ncbi.nlm.nih.gov/30221597/" in source_link(record)
    assert "https://doi.org/" in source_link({"doi": "10.1056/NEJMoa1805819"})
    assert source_link({"title": "No URL", "source_url": "javascript:invalid"}) == "No URL"
    assert plain_passage("<h4>Results</h4>P<0.001") == "Results: P<0.001"
