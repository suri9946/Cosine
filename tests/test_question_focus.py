"""Offline routing, provenance and failure-path checks. Fixtures are not research evidence."""
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import requests

from agents.agent0_router import route_query
from agents.agent1_coverage import QueryContext, classify_record, mechanism_sentences
from agents.agent1_research_agent import ToolUsingResearchAgent, _action_schema
from agents.agent1_tools import PubMedSearchArgs
from agents.knowledge_agent import KnowledgeAgent
from agents.model_runtime import ChemLLMRuntime
from agents.orchestrator import ResearchOrchestrator
from agents.retrieval.pubchem_connector import _classification_entries
from agents.retrieval.question_focus import focus_terms, lookup_query, rank_lookup
from agents.retrieval.source_record import make_source_record


TARGET = "How does caffeine interact with adenosine receptors?"
CLASS = "Is paracetamol a member of the penicillin family of antibiotics?"


@pytest.mark.parametrize("question, focus", [
    (TARGET, "adenosine receptors"),
    ("Explain how caffeine binds to adenosine receptors.", "adenosine receptors"),
    ("How does caffeine act on dopamine receptors?", "dopamine receptors"),
    ("What does caffeine do to serotonin transporters?", "serotonin transporters"),
    ("Describe the interaction between caffeine and adenosine receptors.", "adenosine receptors"),
])
def test_named_target_is_part_of_the_question_not_a_second_drug(question, focus):
    result = route_query(question)
    assert result.workflow == "A"
    assert result.intent_type == "TARGET_LOOKUP"
    assert result.compounds == ["caffeine"]
    assert focus in result.targets_pathways
    assert focus in lookup_query(result.research_query)
    assert result.research_query["evidence_requirements"]["needs_mechanism_context"]
    assert not result.research_query["evidence_requirements"]["needs_contradictory_search"]


@pytest.mark.parametrize("question, focus", [
    (CLASS, "penicillin"), ("Does paracetamol belong to the penicillin family?", "penicillin"),
    ("Is ibuprofen an NSAID?", "nsaid"), ("What drug class is metformin?", ""),
])
def test_class_queries_preserve_the_requested_class(question, focus):
    result = route_query(question)
    assert (result.workflow, result.intent_type, result.is_ambiguous) == ("A", "DRUG_CLASS_LOOKUP", False)
    assert focus_terms(result.research_query)[0] == focus
    assert focus in lookup_query(result.research_query)
    assert not result.research_query["ambiguous_or_unresolved"]


@pytest.mark.parametrize("question", [
    "Does caffeine block adenosine receptors?",
    "How does caffeine interact with adenosine receptors in mice?",
    "Would caffeine improve memory through adenosine receptors?",
    "How does caffeine interact with ibuprofen?",
    "Is caffeine safe with aspirin?",
    "Does paracetamol reduce toxicity compared with aspirin?",
    "Does caffeine affect sleep duration?",
])
def test_proposed_effects_and_combination_questions_still_require_review(question):
    assert route_query(question).workflow == "B"


def test_outcome_not_in_dictionary_remains_in_request():
    result = route_query("Does caffeine affect sleep duration?")
    assert "sleep duration" in result.research_query["endpoints"]


def test_target_with_a_drug_name_is_not_a_combination_in_workflow_b():
    result = route_query("How does caffeine interact with dopamine receptors in mice?")
    assert result.workflow == "B"
    assert result.compounds == ["caffeine"]
    assert "dopamine receptors" in result.targets_pathways
    assert result.experimental_context == ["mice"]


def test_classification_path_requires_an_atc_section():
    values = [{"String": "A01 - Example group"}, {"String": "not a classification"}]
    section = {"Information": [{"Value": {"StringWithMarkup": values}}]}
    assert not _classification_entries({"Record": {"Section": [section]}})
    section["TOCHeading"] = "ATC Code"
    assert _classification_entries({"Record": {"Section": [section]}}) == ["A01 - Example group"]


def record(text):
    return make_source_record(provider="pubmed", title="Fixture", compound_name="caffeine", content=text,
                              source_url="https://example.test/", pmid="test-only")


@pytest.mark.parametrize("passage", [
    "Caffeine levels and adenosine receptors were measured separately.",
    "Caffeine and another drug that blocks adenosine receptors were included.",
    "Caffeine blocks dopamine receptors.",
    "METHODS: Caffeine blocks adenosine receptors.",
    "We investigated whether caffeine blocks adenosine receptors.",
    "Caffeine blocks adenosine receptors...",
])
def test_mentions_unrelated_targets_and_truncated_text_are_not_answers(passage):
    assert not rank_lookup([record(passage)], route_query(TARGET).research_query)


def test_missing_direct_class_evidence_is_not_a_negative_answer():
    retrieved = record("Paracetamol and penicillin were listed in the same survey.")
    assert not rank_lookup([retrieved], route_query(CLASS).research_query)


def test_target_specific_investigation_rejects_different_target_even_for_same_subject():
    question = "Does caffeine block adenosine receptors?"
    ctx = QueryContext.from_research_query(question, route_query(question).research_query)
    assert ctx.targets == ("adenosine receptors",)
    unrelated = record("Caffeine blocks dopamine receptors.")
    assert classify_record(unrelated, ctx) == "COMPOUND_MENTION_ONLY"
    assert not mechanism_sentences(unrelated.content, ctx.compounds, ctx.targets)


def test_provider_failure_can_preserve_a_cited_answer_and_flag_degradation(tmp_path):
    literature = Mock()
    literature._search_pubmed.side_effect = requests.Timeout()
    sentence = "Caffeine interacts with adenosine receptors."
    literature._search_europe_pmc.return_value = [SimpleNamespace(
        title="Fixture", authors=[], journal="", year="", doi="test-only", pmid="test-id", pmcid="",
        abstract=sentence, source_url="https://example.test/")]
    retriever = KnowledgeAgent(literature_agent=literature)
    engine = ResearchOrchestrator(retriever=retriever, audit_dir=tmp_path)
    with patch("agents.knowledge_agent.lookup_compound", return_value={"found": False}), \
         patch("agents.knowledge_agent.get_drug_label", return_value={"label_status": "NOT_FOUND"}), \
         patch("agents.knowledge_agent.search_inactive_ingredients") as iid, \
         patch.object(engine.llm.client, "chat") as chat:
        result = engine.run(TARGET)
    chat.assert_not_called()
    iid.assert_not_called()
    assert result.workflow == "A"
    assert result.source_status["pubmed"] == "TIMEOUT"
    assert result.source_status["europepmc"] == "AVAILABLE"
    assert result.technical_execution_failure and not result.actual_answer_approved
    assert result.status == "COMPLETED" and sentence in result.answer
    assert result.evidence[0]["doi"] == "test-only" and "PMID test-id" in result.answer
    assert all(row["status"] == "skipped" for row in result.execution_path[-3:])
    for method in (literature._search_pubmed, literature._search_europe_pmc):
        assert "adenosine receptors" in method.call_args.args[0]
        assert "no effect" not in method.call_args.args[0]


def test_action_grammar_sent_to_ollama_requires_arguments_in_each_tool_branch():
    client = Mock()
    client.chat.return_value = SimpleNamespace(content=json.dumps({"action":"finish","reason":"done"}), raw={})
    schema = _action_schema({"pubmed_search": SimpleNamespace(args_model=PubMedSearchArgs)})
    ChemLLMRuntime(client).session("agent1_retrieval", "test").generate_json("test", schema)
    wire = client.chat.call_args.kwargs["format"]
    assert set(wire) == {"oneOf"}
    call, finish = wire["oneOf"]
    assert "arguments" in call["required"]
    assert "query" in call["properties"]["arguments"]["required"]
    assert "tool" not in finish["properties"] and finish["additionalProperties"] is False


def test_unrelated_plan_is_never_replayed_by_fallback():
    ctx = QueryContext.from_research_query(TARGET, route_query(TARGET).research_query)
    planned = {"source":"chemllm", "evidence_needs":[{"category":"direct",
               "preferred_tool":"pubmed_search","first_query":"caffeine AND unrelated"}]}
    assert ToolUsingResearchAgent._planned_search(ctx, planned) is None
    planned["evidence_needs"][0]["first_query"] = "caffeine AND adenosine receptors AND ibuprofen"
    assert ToolUsingResearchAgent._planned_search(ctx, planned) is None
