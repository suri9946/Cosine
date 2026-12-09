"""Selective, bounded Agent 0 planning layered over deterministic routing.

The router remains authoritative. The model is called only when query complexity
indicates that extracting additional experimental context could help retrieval.
Model output is additive, query-grounded, run-scoped, and cached without run data.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import OrderedDict
from typing import Any, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, StrictStr, ValidationError

from agents.agent0_router import ROUTER_VERSION, WORKFLOW_A, RouterResult
from agents.ollama_client import AGENT0_MODEL, OllamaClient, OllamaError


SCHEMA_VERSION = "cosin.research-plan.v2"
PROMPT_VERSION = "agent0_additive_planner_v2"
_MAX_ITEMS = 12
_MAX_PHRASE_WORDS = 6
_MAX_CACHE_ENTRIES = 128
_DEFAULT_TIMEOUT_SECONDS = 8.0
_EXPLICIT_CONTEXT_CUES = (
    "in vitro", "in vivo", "cell line", "macrophage", "hepatocyte", "patient",
    "clinical", "mouse", "mice", "rat", "rats", "zebrafish", "organoid",
    "dose", "dosage", "concentration", "mg/kg", "mg per kg", "micromolar",
    "nanomolar", "millimolar", "formulation", "excipient", "tablet", "capsule",
)
_CONCENTRATION_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg\s*/\s*kg|mg|g|mcg|µg|ug|mm|um|µm|nm|mM|uM|nM|%)\b",
    re.IGNORECASE,
)


class _PlannerDraft(BaseModel):
    """Only additive context fields; routing and extracted entities are excluded."""

    model_config = ConfigDict(extra="forbid", strict=True)

    biological_systems: list[StrictStr] = Field(max_length=_MAX_ITEMS)
    species: list[StrictStr] = Field(max_length=_MAX_ITEMS)
    disease_contexts: list[StrictStr] = Field(max_length=_MAX_ITEMS)
    formulations: list[StrictStr] = Field(max_length=_MAX_ITEMS)
    excipients: list[StrictStr] = Field(max_length=_MAX_ITEMS)
    dosage_or_concentration: list[StrictStr] = Field(max_length=_MAX_ITEMS)
    retrieval_concepts: list[StrictStr] = Field(max_length=_MAX_ITEMS)


class ResearchPlan(BaseModel):
    """Validated plan and profiling metadata stored in the current run audit."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal["cosin.research-plan.v2"]
    run_id: StrictStr
    original_query: StrictStr = Field(min_length=1)
    workflow: Literal["A", "B"]
    intent_type: StrictStr
    routing_confidence: float = Field(ge=0.0, le=1.0)
    planner_status: Literal[
        "LLM_VALIDATED", "CACHED_VALIDATED", "DETERMINISTIC_SUFFICIENT", "DETERMINISTIC_FALLBACK"
    ]
    planning_reason: StrictStr
    model: StrictStr
    model_invoked: bool
    cache_hit: bool
    planning_latency_ms: int = Field(ge=0)
    model_latency_ms: int | None = Field(default=None, ge=0)
    planning_breakdown_ms: dict[str, int]
    prompt_template_version: Literal["agent0_additive_planner_v2"]
    generation_config: dict[str, Any]
    compounds: list[StrictStr]
    compound_synonyms: dict[str, list[StrictStr]]
    parent_compound: StrictStr | None
    proposed_modification: StrictStr | None
    modification_position: StrictStr | None
    requested_endpoints: list[StrictStr]
    targets_pathways: list[StrictStr]
    mechanisms: list[StrictStr]
    experimental_context: list[StrictStr]
    biological_systems: list[StrictStr]
    species: list[StrictStr]
    disease_contexts: list[StrictStr]
    formulations: list[StrictStr]
    excipients: list[StrictStr]
    dosage_or_concentration: list[StrictStr]
    comparison_requested: bool
    combination_requested: bool
    ambiguous: bool
    ambiguity_reason: StrictStr | None
    unresolved_entities: list[StrictStr]
    research_objective: StrictStr
    retrieval_concepts: list[StrictStr]
    unresolved_items: list[StrictStr]
    warnings: list[StrictStr]


_DRAFT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        field: {"type": "array", "items": {"type": "string"}}
        for field in (
            "biological_systems", "species", "disease_contexts", "formulations",
            "excipients", "dosage_or_concentration", "retrieval_concepts",
        )
    },
    "required": [
        "biological_systems", "species", "disease_contexts", "formulations",
        "excipients", "dosage_or_concentration", "retrieval_concepts",
    ],
}


def _clean_phrase(value: str) -> str:
    return " ".join(value.casefold().split()).strip(" \t\r\n.,;:!?()[]{}\"'")


def _contains_phrase(query: str, phrase: str) -> bool:
    cleaned = _clean_phrase(phrase)
    source = _clean_phrase(query)
    return bool(cleaned) and cleaned in source


def _unique(values: Sequence[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = " ".join(str(value).split()).strip()
        key = _clean_phrase(text)
        if text and key not in seen:
            result.append(text)
            seen.add(key)
    return result


def _timeout_from_environment() -> float:
    try:
        value = float(os.getenv("COSIN_AGENT0_PLANNER_TIMEOUT_SECONDS", str(_DEFAULT_TIMEOUT_SECONDS)))
    except (TypeError, ValueError):
        return _DEFAULT_TIMEOUT_SECONDS
    return value if 0.25 <= value <= 120.0 else _DEFAULT_TIMEOUT_SECONDS


class ScientificResearchPlanner:
    """Selective Pydantic-validated planning with bounded inference and fallback."""

    prompt_version = PROMPT_VERSION

    def __init__(
        self,
        client: OllamaClient | None = None,
        *,
        enabled: bool = False,
        model: str = AGENT0_MODEL,
        timeout_seconds: float | None = None,
        cache_enabled: bool = True,
    ) -> None:
        if not model.strip():
            raise ValueError("Agent 0 model must be a non-empty configured identifier")
        configured_timeout = _timeout_from_environment() if timeout_seconds is None else float(timeout_seconds)
        if not 0.25 <= configured_timeout <= 120.0:
            raise ValueError("Agent 0 planner timeout must be between 0.25 and 120 seconds")
        connect_timeout = min(2.0, configured_timeout)
        self.client = client or OllamaClient(
            timeout=(connect_timeout, configured_timeout), num_ctx=2048,
        )
        # If a real Ollama client is supplied, enforce the same configured limit.
        # Test doubles and other adapters are not modified.
        if isinstance(self.client, OllamaClient):
            self.client.timeout = (connect_timeout, configured_timeout)
        self.enabled = bool(enabled)
        self.model = model
        self.timeout_seconds = configured_timeout
        self.connect_timeout_seconds = connect_timeout
        self.cache_enabled = bool(cache_enabled)
        self._cache: OrderedDict[str, dict[str, list[str]]] = OrderedDict()

    @property
    def generation_config(self) -> dict[str, Any]:
        return {
            "temperature": 0.0,
            "num_ctx": 2048,
            "max_tokens": 256,
            "max_attempts": 1,
            "connect_timeout_seconds": self.connect_timeout_seconds,
            "read_timeout_seconds": self.timeout_seconds,
            "cache_enabled": self.cache_enabled,
        }

    @staticmethod
    def _fallback_values(query: str, route: RouterResult, run_id: str) -> dict[str, Any]:
        compounds = _unique(route.compounds or ([route.compound_name] if route.compound_name else []))
        synonyms = {
            name: _unique((route.compound_synonyms or {}).get(name, []))
            for name in compounds
        }
        unresolved: list[str] = []
        if route.parent_compound is None and route.proposed_modification:
            unresolved.append("parent compound is unresolved")
        if route.proposed_modification and (not route.modification_position or route.modification_position == "unspecified"):
            unresolved.append("modification position is unspecified")
        if route.is_ambiguous and route.ambiguity_reason:
            unresolved.append(route.ambiguity_reason)
        unresolved_entities: list[str] = []
        if route.structure_resolution_status == "unresolved_underspecified":
            unresolved_entities.append("modified derivative structure is underspecified")
        if not compounds and route.intent_type not in {"GENERAL_EDUCATION", "AMBIGUOUS"}:
            unresolved_entities.append("compound identity was not resolved from the query")

        objective_by_intent = {
            "COMPOUND_LOOKUP": "Retrieve factual compound information",
            "TOXICITY_LOOKUP": "Retrieve toxicity and safety source context",
            "COMPOUND_COMPARISON": "Compare the explicitly named compounds",
            "DRUG_COMBINATION": "Investigate the explicitly named drug combination",
            "CHEMICAL_MODIFICATION": "Investigate the stated chemical modification",
            "FORMULATION_CHANGE": "Investigate the stated formulation change",
            "MECHANISM_QUERY": "Investigate the stated mechanism question",
            "HYPOTHESIS_TEST": "Assess the original scientific hypothesis",
        }
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "original_query": query,
            "workflow": route.workflow,
            "intent_type": route.intent_type,
            "routing_confidence": float(route.confidence),
            "planner_status": "DETERMINISTIC_SUFFICIENT",
            "planning_reason": "Deterministic router provides sufficient planning detail.",
            "model": "",
            "model_invoked": False,
            "cache_hit": False,
            "planning_latency_ms": 0,
            "model_latency_ms": None,
            "planning_breakdown_ms": {},
            "prompt_template_version": PROMPT_VERSION,
            "generation_config": {},
            "compounds": compounds,
            "compound_synonyms": synonyms,
            "parent_compound": route.parent_compound,
            "proposed_modification": route.proposed_modification,
            "modification_position": route.modification_position,
            "requested_endpoints": _unique(route.proposed_effects),
            "targets_pathways": _unique(route.targets_pathways),
            "mechanisms": _unique(route.targets_pathways),
            "experimental_context": _unique(route.experimental_context),
            "biological_systems": [],
            "species": [],
            "disease_contexts": [],
            "formulations": [],
            "excipients": _unique(route.excipients),
            "dosage_or_concentration": [],
            "comparison_requested": bool(route.comparison_requested),
            "combination_requested": bool(route.combination_requested),
            "ambiguous": bool(route.is_ambiguous),
            "ambiguity_reason": route.ambiguity_reason,
            "unresolved_entities": _unique(unresolved_entities),
            "research_objective": objective_by_intent.get(
                route.intent_type, "Investigate the original query using traceable sources"
            ),
            "retrieval_concepts": [],
            "unresolved_items": _unique(unresolved),
            "warnings": [],
        }

    @staticmethod
    def _planning_reason(query: str, route: RouterResult) -> str | None:
        """Select planning only when additional context may change retrieval."""
        if route.workflow == WORKFLOW_A:
            return None
        if route.is_ambiguous and len(query.split()) >= 8:
            return "Long ambiguous query may need additional context extraction."
        if route.comparison_requested or route.combination_requested or len(route.compounds) > 1:
            return "Multi-compound or combination question may benefit from context-specific retrieval terms."
        if len(route.proposed_effects) > 1 or len(route.targets_pathways) > 1:
            return "Multiple endpoints or pathways may benefit from context-specific retrieval terms."

        normalized_query = _clean_phrase(query)
        known = [
            *(route.compounds or ([route.compound_name] if route.compound_name else [])),
            route.parent_compound or "", route.proposed_modification or "",
            *route.proposed_effects, *route.targets_pathways,
            *route.experimental_context, *route.excipients,
        ]
        unknown_context = any(
            cue in normalized_query
            and not any(cue in _clean_phrase(value) for value in known if value)
            for cue in _EXPLICIT_CONTEXT_CUES
        )
        if unknown_context or _CONCENTRATION_PATTERN.search(query):
            return "Explicit experimental or dosing context is not fully represented by the deterministic router."
        if len(query.split()) >= 24 and len(re.findall(r"\b(?:and|whereas|while|versus|compared)\b", normalized_query)) >= 2:
            return "Long multi-clause question may need additional context extraction."
        return None

    @staticmethod
    def _known_terms(route: RouterResult) -> set[str]:
        return {
            _clean_phrase(value)
            for value in (
                *(route.compounds or ([route.compound_name] if route.compound_name else [])),
                route.parent_compound or "", route.proposed_modification or "",
                *route.proposed_effects, *route.targets_pathways,
                *route.experimental_context, *route.excipients,
            )
            if value
        }

    @staticmethod
    def _validate_grounding(draft: _PlannerDraft, query: str, route: RouterResult) -> None:
        known = ScientificResearchPlanner._known_terms(route)
        for field_name in _DRAFT_SCHEMA["required"]:
            for phrase in getattr(draft, field_name):
                if not phrase.strip() or len(phrase.split()) > _MAX_PHRASE_WORDS:
                    raise ValueError(f"planner {field_name} contains an empty or overlong phrase")
                if not _contains_phrase(query, phrase):
                    raise ValueError(f"planner {field_name} contains a phrase not present in the query")
                if _clean_phrase(phrase) in known:
                    raise ValueError(f"planner {field_name} repeats information already extracted by the router")

    @staticmethod
    def _cache_key(query: str, route: RouterResult, model: str) -> str:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "prompt_version": PROMPT_VERSION,
            "router_version": ROUTER_VERSION,
            "model": model,
            "query": query,
            "route": {
                "workflow": route.workflow,
                "intent_type": route.intent_type,
                "compounds": route.compounds,
                "parent_compound": route.parent_compound,
                "proposed_modification": route.proposed_modification,
                "modification_position": route.modification_position,
                "proposed_effects": route.proposed_effects,
                "targets_pathways": route.targets_pathways,
                "experimental_context": route.experimental_context,
                "excipients": route.excipients,
                "ambiguous": route.is_ambiguous,
            },
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @staticmethod
    def _apply_additions(values: dict[str, Any], additions: dict[str, list[str]], route: RouterResult) -> None:
        known = ScientificResearchPlanner._known_terms(route)
        for field_name, phrases in additions.items():
            values[field_name] = _unique([
                *values.get(field_name, []),
                *(phrase for phrase in phrases if _clean_phrase(phrase) not in known),
            ])

    def _make_plan(
        self,
        values: dict[str, Any],
        *,
        status: str,
        reason: str,
        started: float,
        breakdown: dict[str, int],
        model_latency_ms: int | None = None,
        cache_hit: bool = False,
        warning: str | None = None,
    ) -> ResearchPlan:
        values = dict(values)
        values.update({
            "planner_status": status,
            "planning_reason": reason,
            "model": self.model,
            "model_invoked": model_latency_ms is not None,
            "cache_hit": cache_hit,
            "planning_latency_ms": round((time.perf_counter() - started) * 1000),
            "model_latency_ms": model_latency_ms,
            "planning_breakdown_ms": dict(breakdown),
            "prompt_template_version": PROMPT_VERSION,
            "generation_config": self.generation_config,
        })
        warnings = list(values.get("warnings") or [])
        if warning:
            warnings.append(warning)
        values["warnings"] = _unique(warnings)
        return ResearchPlan.model_validate(values)

    def plan(self, query: str, route: RouterResult, *, run_id: str) -> ResearchPlan:
        """Plan quickly; use one short model request only for selected complex inputs."""
        query = (query or "").strip()
        if not query:
            raise ValueError("research planning requires the original non-empty query")
        started = time.perf_counter()
        breakdown: dict[str, int] = {}
        values = self._fallback_values(query, route, run_id)
        reason = self._planning_reason(query, route)
        if route.workflow == WORKFLOW_A:
            return self._make_plan(
                values, status="DETERMINISTIC_SUFFICIENT", reason="Workflow A uses deterministic routing only.",
                started=started, breakdown=breakdown,
            )
        if not self.enabled:
            return self._make_plan(
                values, status="DETERMINISTIC_FALLBACK", reason="LLM planning is disabled by configuration.",
                started=started, breakdown=breakdown,
            )
        if reason is None:
            return self._make_plan(
                values, status="DETERMINISTIC_SUFFICIENT",
                reason="Deterministic router already covers the simple query.",
                started=started, breakdown=breakdown,
            )

        cache_key = self._cache_key(query, route, self.model)
        if self.cache_enabled and cache_key in self._cache:
            cache_start = time.perf_counter()
            additions = self._cache.pop(cache_key)
            self._cache[cache_key] = additions
            self._apply_additions(values, additions, route)
            breakdown["cache_lookup"] = round((time.perf_counter() - cache_start) * 1000)
            return self._make_plan(
                values, status="CACHED_VALIDATED", reason=reason + " Cached validated context was reused.",
                started=started, breakdown=breakdown, cache_hit=True,
            )

        prompt_start = time.perf_counter()
        prompt = {
            "original_query": query,
            "already_extracted": {
                "compounds": values["compounds"],
                "modification": values["proposed_modification"],
                "endpoints": values["requested_endpoints"],
                "targets_pathways": values["targets_pathways"],
                "experimental_context": values["experimental_context"],
                "excipients": values["excipients"],
            },
            "task": "Return only additional, explicitly stated experimental context and retrieval phrases not already extracted.",
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "You are COSIN Agent 0. Return one JSON object matching the supplied schema. "
                    "Extract only additional exact phrases from original_query that are absent from already_extracted. "
                    "Do not repeat compounds, modifications, endpoints, targets, pathways, or context already listed. "
                    "Never infer identities, dose, species, disease, mechanisms, or endpoints. Leave unknown arrays empty."
                ),
            },
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ]
        breakdown["prompt_build"] = round((time.perf_counter() - prompt_start) * 1000)

        call_start = time.perf_counter()
        try:
            response = self.client.chat(
                self.model,
                messages,
                temperature=0.0,
                max_tokens=256,
                num_ctx=2048,
                format=_DRAFT_SCHEMA,
                verify_model=False,
            )
        except OllamaError as exc:
            model_latency = round((time.perf_counter() - call_start) * 1000)
            breakdown["model_request"] = model_latency
            return self._make_plan(
                values, status="DETERMINISTIC_FALLBACK", reason=reason,
                started=started, breakdown=breakdown, model_latency_ms=model_latency,
                warning=f"Agent 0 planner used deterministic fallback after {type(exc).__name__}.",
            )
        model_latency = round((time.perf_counter() - call_start) * 1000)
        breakdown["model_request"] = model_latency
        if model_latency > round((self.timeout_seconds + self.connect_timeout_seconds) * 1000):
            return self._make_plan(
                values, status="DETERMINISTIC_FALLBACK", reason=reason,
                started=started, breakdown=breakdown, model_latency_ms=model_latency,
                warning="Agent 0 model response exceeded the configured request latency limit; deterministic plan retained.",
            )

        validation_start = time.perf_counter()
        try:
            if response.raw.get("done") is False or str(response.raw.get("done_reason", "")).lower() in {"length", "max_tokens"}:
                raise ValueError("planner response was truncated")
            draft = _PlannerDraft.model_validate(json.loads(response.content))
            self._validate_grounding(draft, query, route)
            additions = draft.model_dump()
            self._apply_additions(values, additions, route)
            breakdown["response_validation"] = round((time.perf_counter() - validation_start) * 1000)
            if self.cache_enabled:
                self._cache[cache_key] = additions
                self._cache.move_to_end(cache_key)
                while len(self._cache) > _MAX_CACHE_ENTRIES:
                    self._cache.popitem(last=False)
            return self._make_plan(
                values, status="LLM_VALIDATED", reason=reason,
                started=started, breakdown=breakdown, model_latency_ms=model_latency,
            )
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            breakdown["response_validation"] = round((time.perf_counter() - validation_start) * 1000)
            return self._make_plan(
                values, status="DETERMINISTIC_FALLBACK", reason=reason,
                started=started, breakdown=breakdown, model_latency_ms=model_latency,
                warning=f"Agent 0 planner output was rejected ({type(exc).__name__}); deterministic plan retained.",
            )
