"""Agent 1 — ChemLLM autonomous, tool-using research agent (Workflow B).

ChemLLM plans retrieval, selects approved tools, constructs their arguments,
inspects the returned records and asks for follow-up searches, inside hard
budgets.  Everything that touches the outside world or decides a fact is Python:

* the ``ToolRuntime`` executes the real provider connectors, validates every
  argument, enforces budgets and compound isolation, and stamps provenance;
* relevance is classified by deterministic rules — the model may only *demote*
  a record, never promote it, and may cite only record ids it was actually shown;
* evidence sufficiency is computed by ``evaluate_coverage``; the model's opinion
  that "enough has been found" has no effect;
* the finished ``EvidencePackage`` is sealed with an integrity digest before
  Agent 2 starts.

If ChemLLM is unavailable or produces unusable output, Agent 1 records the failure
and falls back to a small bounded deterministic search sequence executed through
the same tool runtime; the package is then labelled ``DETERMINISTIC_FALLBACK`` and
the model failure is in the audit.  A fallback never claims the model ran.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Mapping

from agents.agent1_coverage import (
    CATEGORY_ORDER,
    LITERATURE_PROVIDERS,
    MODEL_VERDICT_TO_CATEGORY,
    RELEVANT_CATEGORIES,
    QueryContext,
    build_study_links,
)
from agents.agent1_tools import (
    PURPOSES,
    TOOL_REGISTRY_VERSION,
    ProviderConnectors,
    ToolBudgets,
    ToolOutcome,
    ToolRuntime,
)
from agents.knowledge_agent import KnowledgeAgent, RetrievalResult
from agents.knowledge_graph import KnowledgeGraphEngine
from agents.literature_verification_agent import LiteratureVerificationAgent
from agents.model_runtime import ChemLLMRuntime, ModelOutputInvalid, OllamaError
from agents.retrieval.pubchem_connector import extract_toxicity_contexts
from agents.retrieval.source_record import (
    EvidencePackage,
    SourceRecord,
    ToxicityContext,
    freeze_package,
)

AGENT1_PROMPT_VERSION = "agent1_tool_research_v1"

AGENT1_SYSTEM_PROMPT = (
    "You are COSIN Agent 1, a scientific retrieval strategist. You never answer the research question and "
    "never write findings. You decide which approved retrieval tools to call and with which arguments.\n"
    "Rules:\n"
    "1. Use ONLY the listed tools. Tool results are the only evidence. Never invent records, PMIDs, DOIs, titles or compounds.\n"
    "2. The requested compounds are fixed by the user; you cannot add, remove or rename them. Other drugs may be looked up "
    "only as comparison context (role=comparator_context with a justification) and are never requested compounds.\n"
    "3. The proposed modification is a hypothesis, not a verified compound. Do not invent a derivative, position or structure.\n"
    "4. Cover: direct evidence, the unmodified baseline compound, the modification, mechanism, the endpoint, contradictory "
    "findings, and comparators when the question asks for them.\n"
    "5. Use focused queries and never repeat a query. Stay inside the budget.\n"
    "6. Answer with a single JSON object and nothing else."
)

_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "objective": {"type": "string"},
        "evidence_needs": {"type": "array", "items": {"type": "object", "properties": {
            "category": {"type": "string", "enum": list(PURPOSES)},
            "why": {"type": "string"},
            "first_query": {"type": "string"},
            "preferred_tool": {"type": "string"},
        }, "required": ["category", "why", "first_query", "preferred_tool"]}},
    },
    "required": ["objective", "evidence_needs"],
}

_ARG_PROPERTIES = {
    "query": {"type": "string"}, "max_results": {"type": "integer"}, "purpose": {"type": "string", "enum": list(PURPOSES)},
    "pmids": {"type": "array", "items": {"type": "string"}}, "pmid": {"type": "string"}, "pmcid": {"type": "string"},
    "include_full_text": {"type": "boolean"}, "compound": {"type": "string"},
    "role": {"type": "string", "enum": ["requested", "comparator_context"]}, "justification": {"type": "string"},
    "terms": {"type": "array", "items": {"type": "string"}}, "start": {"type": "string"},
    "max_depth": {"type": "integer"}, "max_edges": {"type": "integer"}, "max_nodes": {"type": "integer"},
    "record_id": {"type": "string"}, "max_chars": {"type": "integer"},
}


def _action_schema(tool_names: list[str]) -> dict[str, Any]:
    """Step 1: choose a tool (or finish). Arguments are requested separately against that tool's own schema."""
    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["call_tool", "finish"]},
            "tool": {"type": "string", "enum": tool_names},
            "reason": {"type": "string"},
        },
        "required": ["action", "tool", "reason"],
    }


def _arguments_schema(model: Any) -> dict[str, Any]:
    """Step 2: a JSON schema containing only the chosen tool's own parameters."""
    fields = model.model_fields
    properties = {name: _ARG_PROPERTIES[name] for name in fields if name in _ARG_PROPERTIES}
    required = [name for name, f in fields.items() if f.is_required() and name in properties]
    return {"type": "object", "properties": properties, "required": required}


_ASSESS_SCHEMA = {
    "type": "object",
    "properties": {
        "assessments": {"type": "array", "items": {"type": "object", "properties": {
            "record_id": {"type": "string"},
            "relevance": {"type": "string", "enum": list(MODEL_VERDICT_TO_CATEGORY)},
            "covers": {"type": "array", "items": {"type": "string",
                       "enum": ["parent_compound", "modification", "endpoint", "mechanism", "contradiction", "comparator"]}},
            "rationale": {"type": "string"},
        }, "required": ["record_id", "relevance", "covers", "rationale"]}},
        "missing_evidence": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["assessments", "missing_evidence"],
}

_CATEGORY_WEIGHT = {
    "EXACT_DIRECT_EVIDENCE": 2.00, "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE": 1.60,
    "INDIRECT_MECHANISTIC_EVIDENCE": 1.25, "COMPOUND_MENTION_ONLY": 0.45, "IRRELEVANT_EVIDENCE": 0.10,
}
_PROVIDER_WEIGHT = {"pubmed": 1.25, "europepmc": 1.25, "dailymed": 1.15, "pubchem": 1.10, "fda_inactive": 1.10}
_MODEL_UNAVAILABLE = ("OllamaUnavailable", "OllamaModelUnavailable", "OllamaRequestFailed")


@dataclass
class _ModelLog:
    model: str
    calls: int = 0
    failures: list[dict[str, str]] = field(default_factory=list)
    invalid_actions: int = 0
    plan_source: str = "NOT_RUN"
    assessment_batches: int = 0
    assessments_accepted: int = 0
    assessments_rejected: int = 0
    promotions_ignored: int = 0
    recommended_searches: list[str] = field(default_factory=list)
    stop_reason: str = ""

    def fail(self, stage: str, exc: Exception) -> None:
        self.failures.append({"stage": stage, "error": type(exc).__name__, "message": str(exc)[:200]})


def _clip(text: Any, limit: int) -> str:
    return " ".join(str(text or "").split())[:limit]


class ToolUsingResearchAgent:
    """Agent 1 for Workflow B. Construct once; ``run`` is independent per research run."""

    def __init__(
        self,
        llm: ChemLLMRuntime,
        *,
        literature_agent: LiteratureVerificationAgent | None = None,
        connectors: ProviderConnectors | None = None,
        budgets: ToolBudgets | None = None,
        enable_kg: bool = True,
        kg_engine: KnowledgeGraphEngine | None = None,
        top_k: int = 8,
        clock: Any = None,
    ) -> None:
        self._clock = clock
        self.llm = llm
        self._literature_agent = literature_agent
        self._connectors = connectors
        self.budgets = budgets or ToolBudgets.from_env()
        self.enable_kg = bool(enable_kg)
        self._kg_engine = kg_engine
        self.top_k = top_k

    @property
    def model(self) -> str:
        return self.llm.model

    # ------------------------------------------------------------------ helpers
    def _make_connectors(self) -> ProviderConnectors:
        if self._connectors is not None:
            return self._connectors
        if self._literature_agent is None:
            self._literature_agent = LiteratureVerificationAgent(max_results_per_provider=8)
        return ProviderConnectors.default(self._literature_agent)

    @staticmethod
    def _brief(question: str, rq: Mapping[str, Any]) -> str:
        mod = rq.get("modification") or {}
        hypothesis = rq.get("hypothesis") or {}
        requirements = rq.get("evidence_requirements") or {}
        lines = [f"Research question: {question}"]
        compounds = rq.get("requested_compounds") or []
        synonyms = rq.get("verified_synonyms") or {}
        if compounds:
            parts = [f"{c}" + (f" (verified synonyms: {', '.join(synonyms[c])})" if synonyms.get(c) else "") for c in compounds]
            lines.append("Requested compounds (fixed): " + "; ".join(parts))
        else:
            lines.append("Requested compounds: none named")
        if mod:
            lines.append(
                f"Proposed modification: {mod.get('name')} ({mod.get('operation')} of {mod.get('group')}) on parent "
                f"{rq.get('parent_compound') or 'unresolved'}; position: {mod.get('position')}. "
                "This is a PROPOSED modification, not a verified compound.")
        if rq.get("endpoints"):
            lines.append(f"Endpoint(s): {', '.join(rq['endpoints'])}; hypothesis direction: {hypothesis.get('direction')}"
                         + (" (negated)" if hypothesis.get("negated") else ""))
        if rq.get("comparator_compounds"):
            lines.append(f"Comparator(s) named by the user: {', '.join(rq['comparator_compounds'])}")
        if rq.get("biological_targets"):
            lines.append(f"Targets named: {', '.join(rq['biological_targets'])}")
        if rq.get("missing_information"):
            lines.append(f"Not specified by the user: {', '.join(rq['missing_information'])}")
        if requirements.get("categories"):
            lines.append(f"Evidence categories required: {', '.join(requirements['categories'])}")
        return "\n".join(lines)

    @staticmethod
    def _history_lines(runtime: ToolRuntime, limit: int = 12) -> str:
        rows = []
        for o in runtime.history[-limit:]:
            key = o.arguments.get("query") or o.arguments.get("compound") or o.arguments.get("record_id") or o.arguments.get("start") \
                or ",".join(map(str, o.arguments.get("terms", []) or o.arguments.get("pmids", []) or []))
            rows.append(f"#{o.sequence} {o.tool}({_clip(key, 90)}) -> {o.status} {o.provider_status or ''} new={len(o.new_record_ids)}")
        return "\n".join(rows) or "(no calls yet)"

    # ------------------------------------------------------------------ planning
    def _plan(self, session: Any, runtime: ToolRuntime, brief: str, log: _ModelLog) -> dict[str, Any]:
        catalog = "\n".join(f"- {t['name']}: {t['use']}" for t in runtime.catalog())
        prompt = (
            f"{brief}\n\nApproved tools:\n{catalog}\n\n"
            "Write a prioritized retrieval plan. For each evidence need give its category "
            f"({', '.join(PURPOSES)}), why it is needed, one first search query, and the preferred tool. "
            "first_query must be a real literature search string (not a tool name), different for each need. "
            "Keep each 'why' under 12 words. At most 4 needs, most important first."
        )
        log.calls += 1
        data = session.generate_json(prompt, _PLAN_SCHEMA, max_tokens=1000)
        needs = []
        for item in (data.get("evidence_needs") or [])[:7]:
            if not isinstance(item, dict):
                continue
            category = str(item.get("category") or "")
            tool = str(item.get("preferred_tool") or "")
            first_query = _clip(item.get("first_query"), 200)
            if category not in PURPOSES or tool not in runtime.registry:
                continue
            if first_query in runtime.registry or any(n["first_query"].casefold() == first_query.casefold() for n in needs):
                continue  # a tool name or a repeat is not a query
            needs.append({"category": category, "why": _clip(item.get("why"), 200),
                          "first_query": _clip(item.get("first_query"), 200), "preferred_tool": tool})
        if not needs:
            raise ModelOutputInvalid("plan contained no valid evidence needs")
        return {"objective": _clip(data.get("objective"), 300), "evidence_needs": needs, "source": "chemllm"}

    @staticmethod
    def _deterministic_plan(ctx: QueryContext) -> dict[str, Any]:
        needs = [{"category": "baseline", "why": "verify requested compound identity and baseline literature",
                  "first_query": ctx.compounds[0] if ctx.compounds else ctx.question[:80], "preferred_tool": "pubchem_identity_lookup"}]
        if ctx.modification:
            needs.append({"category": "modification", "why": "direct evidence on the proposed modification",
                          "first_query": f"{ctx.parent or ''} {ctx.modification}".strip(), "preferred_tool": "pubmed_search"})
        if ctx.endpoints:
            needs.append({"category": "endpoint", "why": "evidence for the requested endpoint",
                          "first_query": " ".join(ctx.endpoints[:1]), "preferred_tool": "europepmc_search"})
        needs.append({"category": "contradictory", "why": "look for contradictory findings",
                      "first_query": f"{ctx.compounds[0] if ctx.compounds else ''} no effect", "preferred_tool": "pubmed_search"})
        return {"objective": "deterministic fallback plan", "evidence_needs": needs, "source": "deterministic_fallback"}

    # ------------------------------------------------------------------ the tool loop
    def _action_prompt(self, runtime: ToolRuntime, brief: str, plan: dict[str, Any], round_index: int,
                       feedback: str, gaps: list[str], recent: list[str], recommended: list[str]) -> str:
        needs = "; ".join(f"{n['category']}: {n['first_query']}" for n in plan["evidence_needs"])
        parts = [
            brief,
            f"Plan needs: {needs}",
            f"Round {round_index} of {self.budgets.max_rounds}. Budget left: {runtime.budget_state()}.",
            "Tool calls so far:\n" + self._history_lines(runtime),
        ]
        if recent:
            parts.append("Records returned by your latest calls (cite only these ids when asked):\n" + "\n".join(recent))
        if gaps:
            parts.append("Gaps found by the deterministic coverage check (search for these):\n- " + "\n- ".join(gaps[:6]))
        if recommended:
            parts.append("Your earlier recommended searches: " + "; ".join(recommended[-3:]))
        if feedback:
            parts.append(f"Feedback on your previous action: {feedback}")
        parts.append(
            "Choose the next action: call exactly one approved tool with valid arguments, or finish if no further "
            "search would help. Do not repeat earlier queries. Reply with JSON: "
            '{"action":"call_tool"|"finish","tool":"<name>","arguments":{...},"reason":"..."}.'
        )
        return "\n\n".join(parts)

    def _recent_digests(self, runtime: ToolRuntime, outcomes: list[ToolOutcome], limit: int = 6) -> list[str]:
        lines: list[str] = []
        for outcome in outcomes[-3:]:
            for record_id in outcome.new_record_ids:
                record = runtime.records.get(record_id)
                if record is not None:
                    lines.append(f"{record.record_id} [{record.provider}] {_clip(record.title, 110)} — {_clip(record.content, 150)}")
        return lines[-limit:]

    def _model_time_left(self, runtime: ToolRuntime) -> float:
        return self.budgets.max_total_seconds * self.budgets.model_time_fraction - runtime.elapsed_seconds()

    def _run_round(self, session: Any, runtime: ToolRuntime, brief: str, plan: dict[str, Any], round_index: int,
                   gaps: list[str], log: _ModelLog) -> tuple[int, bool]:
        """Returns (executed tool calls this round, model_unusable)."""
        schema = _action_schema(sorted(runtime.registry))
        feedback, executed, invalid_streak, model_failures = "", 0, 0, 0
        outcomes: list[ToolOutcome] = []
        for _step in range(self.budgets.max_steps_per_round):
            if runtime.exhausted():
                log.stop_reason = log.stop_reason or "budget_exhausted"
                break
            if self._model_time_left(runtime) <= 0:
                log.stop_reason = log.stop_reason or "model_time_budget"
                break
            prompt = self._action_prompt(runtime, brief, plan, round_index, feedback, gaps,
                                         self._recent_digests(runtime, outcomes), log.recommended_searches)
            try:
                log.calls += 1
                action = session.generate_json(prompt, schema, max_tokens=160)
                if action.get("action") == "call_tool":
                    spec = runtime.registry.get(str(action.get("tool") or ""))
                    if spec is not None:
                        log.calls += 1
                        action["arguments"] = session.generate_json(
                            f"{brief}\n\nYou chose the tool '{spec.name}' ({spec.description}). Parameters: {spec.signature}.\n"
                            f"Reason: {_clip(action.get('reason'), 200)}\nTool calls so far:\n{self._history_lines(runtime, 6)}\n"
                            + (f"Gaps to search for: {'; '.join(gaps[:3])}\n" if gaps else "")
                            + "Give ONLY the arguments for this tool as a JSON object. Use a new, focused query that was not used before.",
                            _arguments_schema(spec.args_model), max_tokens=220)
            except (OllamaError, ModelOutputInvalid, ValueError) as exc:
                log.fail("action", exc)
                model_failures += 1
                feedback = "Your last reply was unusable; answer with one valid JSON object."
                if type(exc).__name__ in _MODEL_UNAVAILABLE or model_failures >= 2:
                    return executed, True
                continue
            model_failures = 0
            if action.get("action") == "finish":
                log.stop_reason = "model_finished"
                break
            outcome = runtime.execute(str(action.get("tool") or ""), action.get("arguments") or {}, round_index=round_index)
            outcomes.append(outcome)
            if outcome.status in {"REJECTED", "DUPLICATE_SUPPRESSED", "BUDGET_EXHAUSTED"}:
                log.invalid_actions += 1
                invalid_streak += 1
                feedback = f"{outcome.status}: {outcome.message}"
                if invalid_streak >= self.budgets.max_invalid_actions:
                    log.stop_reason = "too_many_invalid_actions"
                    break
                continue
            invalid_streak = 0
            executed += 1
            feedback = f"{outcome.tool} -> {outcome.status}: {outcome.message[:200]}"
            if outcome.new_record_ids:
                runtime.reclassify()
        return executed, False

    # ------------------------------------------------------------------ bounded record inspection
    def _assess_records(self, session: Any, runtime: ToolRuntime, brief: str, assessed: set[str], log: _ModelLog) -> bool:
        pending = [r for r in runtime.records.values()
                   if r.provider in LITERATURE_PROVIDERS and r.record_id not in assessed]
        size = self.budgets.inspect_batch_size
        for start in range(0, len(pending), size):
            if runtime.time_remaining() <= 0 or self._model_time_left(runtime) <= 0:
                break
            batch = pending[start:start + size]
            ids = {r.record_id for r in batch}
            listing = "\n\n".join(
                f"record_id: {r.record_id}\nprovider: {r.provider}\ntitle: {_clip(r.title, 160)}\ntext: {_clip(r.content, 650)}"
                for r in batch)
            prompt = (
                f"{brief}\n\nAssess ONLY these retrieved records against the research question. For each give its record_id exactly "
                "as shown, relevance (direct_evidence = studies the requested compound/modification and endpoint experimentally; "
                "related_experimental = related experimental work; indirect_context = background or mechanism; "
                "mention_only = names a compound only; unrelated), what it covers, and a one-sentence rationale. "
                "List evidence that is still missing.\n\n" + listing
            )
            try:
                log.calls += 1
                log.assessment_batches += 1
                data = session.generate_json(prompt, _ASSESS_SCHEMA, max_tokens=900)
            except (OllamaError, ModelOutputInvalid, ValueError) as exc:
                log.fail("assessment", exc)
                if type(exc).__name__ in _MODEL_UNAVAILABLE:
                    return False
                continue
            for item in data.get("assessments") or []:
                record_id = str(item.get("record_id") or "") if isinstance(item, dict) else ""
                relevance = str(item.get("relevance") or "") if isinstance(item, dict) else ""
                if record_id not in ids or relevance not in MODEL_VERDICT_TO_CATEGORY or record_id in runtime.model_verdicts:
                    log.assessments_rejected += 1  # invented, out-of-batch, malformed or repeated id
                    continue
                runtime.model_verdicts[record_id] = {
                    "relevance": relevance, "covers": [str(c) for c in (item.get("covers") or [])][:6],
                    "rationale": _clip(item.get("rationale"), 240),
                }
                assessed.add(record_id)
                log.assessments_accepted += 1
            for rec in data.get("missing_evidence") or []:
                if isinstance(rec, str) and rec.strip() and rec.strip() not in log.recommended_searches:
                    log.recommended_searches.append(_clip(rec, 160))
            log.recommended_searches[:] = log.recommended_searches[-6:]
        runtime.reclassify()
        return True

    # ------------------------------------------------------------------ deterministic fallback / safety net
    def _fallback_calls(self, runtime: ToolRuntime, initiated_by: str = "deterministic_fallback") -> int:
        ctx = runtime.ctx
        calls: list[tuple[str, dict[str, Any]]] = []
        for compound in ctx.compounds[:2]:
            calls.append(("pubchem_identity_lookup", {"compound": compound, "role": "requested"}))
        parent = ctx.parent or (ctx.compounds[0] if ctx.compounds else "")
        endpoint = ctx.endpoints[0] if ctx.endpoints else ""
        if ctx.modification:
            mod_terms = '("fluorination" OR "fluorinated" OR "fluoro" OR "fluorine")' if "fluor" in ctx.modification.casefold() \
                else f'("{ctx.modification}")'
            base = f'"{parent}" AND {mod_terms}' if parent else mod_terms
            calls.append(("pubmed_search", {"query": base + (f' AND "{endpoint}"' if endpoint else ""), "purpose": "modification"}))
            calls.append(("europepmc_search", {"query": base, "purpose": "modification"}))
        if parent and endpoint:
            calls.append(("pubmed_search", {"query": f'"{parent}" AND "{endpoint}"', "purpose": "baseline"}))
        if parent:
            calls.append(("pubmed_search", {"query": f'"{parent}" AND ("no effect" OR "did not" OR "no significant")', "purpose": "contradictory"}))
        if len(ctx.compounds) >= 2:
            a, b = ctx.compounds[:2]
            calls.append(("pubmed_search", {"query": f'"{a}" AND "{b}"', "purpose": "comparative"}))
        executed = 0
        for tool, arguments in calls:
            if runtime.hard_exhausted():
                break
            outcome = runtime.execute(tool, arguments, initiated_by=initiated_by)
            if outcome.status in {"TIMEOUT", "ERROR"} and not runtime.hard_exhausted():
                outcome = runtime.execute(tool, arguments, initiated_by=initiated_by)  # one retry of a transient provider failure
            executed += int(outcome.executed)
        return executed

    def _identity_safety_net(self, runtime: ToolRuntime) -> None:
        """Python guarantees requested-compound identity is attempted even if the model skipped it."""
        for compound in runtime.ctx.compounds[:3]:
            looked_up = any(
                o.executed and o.tool in {"pubchem_identity_lookup", "pubchem_properties"}
                and runtime._compound_key(str(o.arguments.get("compound", ""))) == compound for o in runtime.history)
            if not looked_up and not runtime.hard_exhausted():
                runtime.execute("pubchem_identity_lookup", {"compound": compound, "role": "requested"},
                                initiated_by="coverage_controller")

    # ------------------------------------------------------------------ finalization
    @staticmethod
    def _rank(records: list[SourceRecord], ctx: QueryContext) -> list[SourceRecord]:
        question_tokens = KnowledgeAgent._tokenize(ctx.question)
        scored: list[SourceRecord] = []
        for record in records:
            text = f"{record.title} {record.content}".casefold()
            overlap = len(question_tokens & KnowledgeAgent._tokenize(text)) / max(len(question_tokens), 1)
            hits = sum(1 for c in ctx.compounds if c.casefold() in text)
            ep_hits = sum(1 for e in ctx.endpoints if e.casefold() in text)
            score = round(_CATEGORY_WEIGHT.get(record.relevance_category, 0.5) * _PROVIDER_WEIGHT.get(record.provider, 1.0)
                          * (0.4 + overlap + 0.25 * hits + 0.20 * ep_hits + (0.25 if record.experimental_model else 0.0)), 4)
            scored.append(replace(record, relevance_score=score))
        scored.sort(key=lambda r: (CATEGORY_ORDER.index(r.relevance_category), -r.relevance_score))
        return scored

    def _build_result(self, question: str, rq: Mapping[str, Any], ctx: QueryContext, runtime: ToolRuntime, plan: dict[str, Any],
                      log: _ModelLog, mode: str, limit: int, elapsed_ms: int, workflow: str, intent_type: str,
                      router_extraction: Mapping[str, Any] | None = None) -> RetrievalResult:
        run_id = runtime.run_id
        runtime.reclassify()
        records = runtime.final_records()
        report = runtime.coverage_report()
        ranked_all = self._rank(records, ctx)
        kept = [r for r in ranked_all if r.relevance_category != "IRRELEVANT_EVIDENCE"]
        irrelevant_count = len(ranked_all) - len(kept)
        ranked = kept[:limit]
        # A stance (supporting/contradicting) is only meaningful for evidence about the claim itself. Indirect or
        # mention-only records are background: their keyword-derived stance is discarded.
        ranked = [r if r.relevance_category in {"EXACT_DIRECT_EVIDENCE", "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE"}
                  or r.stance == "neutral" else replace(r, stance="neutral") for r in ranked]

        compounds_map: dict[str, dict[str, Any]] = {}
        toxicity: list[ToxicityContext] = []
        for compound in ctx.compounds:
            bundle = runtime.identity.get(compound, {})
            pubchem = bundle.get("pubchem") or {"found": False, "compound_name": compound}
            dailymed = bundle.get("dailymed") or {"label_status": "SKIPPED", "drug_name": compound}
            compounds_map[compound] = {
                "pubchem": pubchem, "dailymed": dailymed, "run_id": run_id,
                "pubchem_source_ids": [r.record_id for r in records if r.provider == "pubchem" and r.compound_name.casefold() in ctx.aliases.get(compound, ())],
                "dailymed_source_ids": [r.record_id for r in records if r.provider == "dailymed" and r.compound_name.casefold() in ctx.aliases.get(compound, ())],
            }
            toxicity.extend(replace(item, run_id=run_id) for item in extract_toxicity_contexts(compound, pubchem, dailymed))

        primary = ctx.compounds[0] if ctx.compounds else ""
        primary_bundle = compounds_map.get(primary, {})
        graph_edges = [replace(edge, run_id=run_id) for edge in runtime.graph_edges.values()]
        study_links = build_study_links(ranked, run_id, runtime.identity)
        history = [o.to_history() for o in runtime.history]
        provider_failures = {
            f"{o.provider}:{o.tool}#{o.sequence}": (o.error or o.status)
            for o in runtime.history if o.status in {"ERROR", "TIMEOUT"}
        }
        coverage = report.coverage
        kg_status = ("DISABLED_BY_EXPERIMENT" if not self.enable_kg else
                     "TRIGGERED" if coverage.graph_fallback_triggered else "NOT_USED_BY_AGENT1")

        package = EvidencePackage(
            original_hypothesis=question,
            # The legacy router fields (intent_type, proposed_modification, compounds, ...) that Agents 2-4 read, plus the
            # validated Agent 0 query object fields. Agent 0's values win; nothing here comes from retrieval.
            router_extraction={**dict(rq), **{k: v for k, v in (router_extraction or {}).items() if k != "research_query"}},
            compounds=compounds_map,
            direct_studies=[r for r in ranked if r.evidence_tier == "direct_hypothesis"],
            individual_compound_studies=[r for r in ranked if r.evidence_tier == "individual_compound"],
            related_studies=[r for r in ranked if r.evidence_tier == "related_work"],
            kg_guided_studies=[r for r in ranked if r.evidence_tier == "kg_guided"],
            graph_paths=[], graph_edges=graph_edges,
            supporting_findings=[r for r in ranked if r.stance == "supporting"],
            contradicting_findings=[r for r in ranked if r.stance == "contradicting"],
            neutral_findings=[r for r in ranked if r.stance == "neutral"],
            toxicity_contexts=toxicity,
            relevance_rationale=[
                f"Agent 1 mode={mode}: {runtime.tool_calls_executed} tool call(s), {len(records)} unique record(s), "
                f"{irrelevant_count} discarded as irrelevant, {len(ranked)} retained; coverage controller "
                f"{coverage.controller_version} => {coverage.sufficiency_status}."],
            coverage=coverage,
            source_status=dict(runtime.source_status),
            adapter_errors=dict(runtime.adapter_errors),
            retrieved_at=datetime.now(timezone.utc).isoformat(),
            run_id=run_id, study_compounds=study_links, kg_fallback_status=kg_status,
            retrieval_mode=mode, retrieval_plan=plan, tool_call_history=history,
            agent1_model={
                "configured_model": self.llm.model, "prompt_template_version": AGENT1_PROMPT_VERSION,
                "tool_registry_version": TOOL_REGISTRY_VERSION, "plan_source": log.plan_source,
                "model_calls": log.calls, "model_failures": log.failures, "invalid_actions": log.invalid_actions,
                "assessment_batches": log.assessment_batches, "assessments_accepted": log.assessments_accepted,
                "assessments_rejected": log.assessments_rejected, "stop_reason": log.stop_reason,
                "model_recommended_searches": list(log.recommended_searches),
                "model_assessments": dict(runtime.model_verdicts),
                "budgets": {k: getattr(self.budgets, k) for k in self.budgets.__dataclass_fields__},
                "budget_used": {"tool_calls": runtime.tool_calls_executed, "provider_requests": runtime.provider_requests,
                                "duplicates_suppressed": runtime.duplicate_attempts, "elapsed_ms": elapsed_ms},
                "sufficiency_decided_by": "python_coverage_controller",
            },
            contradictions=list(report.contradictions),
            missing_evidence=list(report.gaps),
            provider_failures=provider_failures,
            comparator_context={k: v for k, v in runtime.comparator_identity.items()},
        )
        package = freeze_package(package)
        return RetrievalResult(
            question=question, compound_name=primary, workflow=workflow, intent_type=intent_type,
            selected_sources=sorted({o.provider for o in runtime.history if o.executed and o.provider}),
            source_records=ranked,
            compound_data=primary_bundle.get("pubchem") or {"found": False, "compound_name": primary},
            dailymed_data=primary_bundle.get("dailymed") or {"label_status": "SKIPPED", "drug_name": primary},
            source_status=dict(runtime.source_status), adapter_errors=dict(runtime.adapter_errors),
            provider_timings=runtime.provider_timings(), evidence_package=package, graph_data=runtime.kg.to_dict(),
        )

    # ------------------------------------------------------------------ entry point
    def run(self, question: str, *, research_query: Mapping[str, Any], run_id: str, workflow: str = "B",
            intent_type: str = "", top_k: int | None = None,
            router_extraction: Mapping[str, Any] | None = None) -> RetrievalResult:
        started = time.perf_counter()
        ctx = QueryContext.from_research_query(question, research_query)
        runtime = ToolRuntime(
            run_id=run_id, ctx=ctx, connectors=self._make_connectors(), budgets=self.budgets,
            kg_engine=self._kg_engine if self._kg_engine is not None else KnowledgeGraphEngine(load_seed=True),
            enable_kg=self.enable_kg,
            **({"clock": self._clock} if self._clock is not None else {}),
        )
        session = self.llm.session("agent1_retrieval", AGENT1_SYSTEM_PROMPT)
        log = _ModelLog(model=self.llm.model)
        brief = self._brief(question, research_query)
        mode = "CHEMLLM_TOOL_LOOP"

        plan: dict[str, Any]
        model_usable = True
        try:
            plan = self._plan(session, runtime, brief, log)
            log.plan_source = "chemllm"
        except (OllamaError, ModelOutputInvalid, ValueError) as exc:
            log.fail("plan", exc)
            plan = self._deterministic_plan(ctx)
            log.plan_source = "deterministic_fallback"
            model_usable = type(exc).__name__ not in _MODEL_UNAVAILABLE

        assessed: set[str] = set()
        if model_usable:
            for round_index in range(1, self.budgets.max_rounds + 1):
                if self._model_time_left(runtime) <= 0:
                    log.stop_reason = log.stop_reason or "model_time_budget"
                    break
                report = runtime.coverage_report()
                gaps = list(report.gaps) if round_index > 1 else []
                executed, unusable = self._run_round(session, runtime, brief, plan, round_index, gaps, log)
                if executed:
                    model_usable = self._assess_records(session, runtime, brief, assessed, log) and not unusable
                if unusable:
                    model_usable = False
                after = runtime.coverage_report()
                if unusable or runtime.exhausted() or not after.actionable or executed == 0:
                    log.stop_reason = log.stop_reason or ("model_unusable" if unusable else "no_further_progress")
                    break
        model_calls_executed = sum(1 for o in runtime.history if o.executed and o.initiated_by == "model")
        if not model_calls_executed:
            mode = "DETERMINISTIC_FALLBACK"
            log.stop_reason = log.stop_reason or "model_selected_no_tool_calls"
            self._fallback_calls(runtime)
            runtime.reclassify()
        elif runtime.coverage_report().coverage.sufficiency_status != "SUFFICIENT" and not runtime.hard_exhausted():
            # The model stalled or stopped with required evidence categories still uncovered. Python runs the
            # standard searches for those gaps; every such call is labelled as controller-initiated.
            if self._fallback_calls(runtime, initiated_by="coverage_controller"):
                mode = "CHEMLLM_TOOL_LOOP_PYTHON_GAP_FILL"
                log.stop_reason = (log.stop_reason + "; " if log.stop_reason else "") + "python_gap_fill"
            runtime.reclassify()
        self._identity_safety_net(runtime)
        runtime.reclassify()
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        return self._build_result(question, research_query, ctx, runtime, plan, log, mode,
                                  top_k or self.top_k, elapsed_ms, workflow, intent_type, router_extraction)
