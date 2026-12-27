"""Agent 1 tool registry and bounded, provenance-preserving tool runtime.

ChemLLM may *select* a registered tool and *construct arguments* for it.  It can
never run code, shell, SQL, arbitrary HTTP or filesystem operations: the only
things reachable from a model decision are the handlers registered below, each of
which wraps an existing provider connector.  Python — not the model — validates
every argument, enforces budgets and compound isolation, executes the provider,
creates every ``SourceRecord`` and stamps provenance.

Every call is recorded (arguments, status, provider status, timing, record ids);
tool *failures* (ERROR / TIMEOUT) are kept distinct from *empty* results (EMPTY).
"""

from __future__ import annotations

import json
import os
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from itertools import count
from typing import Any, Callable, Literal, Mapping, Sequence

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from agents.agent1_coverage import (
    LITERATURE_PROVIDERS,
    QueryContext,
    apply_model_verdict,
    classify_record,
    evaluate_coverage,
)
from agents.knowledge_graph import KnowledgeGraphEngine
from agents.provider_errors import provider_exception_details
from agents.retrieval.source_record import (
    GraphEdge,
    SourceRecord,
    compute_content_hash,
    make_source_record,
)

TOOL_REGISTRY_VERSION = "agent1_tools_v2"
# provider that a provider-backed tool talks to (used to attribute failures that raise before a result exists)
_TOOL_PROVIDER = {
    "pubmed_search": "pubmed", "pubmed_fetch_abstracts": "pubmed",
    "europepmc_search": "europepmc", "europepmc_fetch_record": "europepmc",
    "pubchem_identity_lookup": "pubchem", "pubchem_properties": "pubchem",
    "dailymed_label": "dailymed", "fda_iid_lookup": "fda_inactive",
}
PURPOSES = ("direct", "baseline", "modification", "mechanism", "endpoint", "contradictory", "comparative")
_PURPOSE_TIER = {
    "direct": "direct_hypothesis", "modification": "direct_hypothesis", "contradictory": "direct_hypothesis",
    "baseline": "individual_compound", "mechanism": "related_work", "endpoint": "related_work",
    "comparative": "related_work",
}
_CIRCUIT_CONNECTION_ERRORS = frozenset({
    "connectionerror", "proxyerror", "newconnectionerror", "namelookuperror",
    "name resolution error", "gaierror", "connecttimeout",
})
_CIRCUIT_FAILURE_THRESHOLD = 2
Purpose = Literal["direct", "baseline", "modification", "mechanism", "endpoint", "contradictory", "comparative"]
_STOP = frozenset("the and for with that this from what does how are was were into about using of in on to a an or not".split())


# ----------------------------------------------------------------------------
# Budgets
# ----------------------------------------------------------------------------
def _env_number(name: str, default: float, kind: type = float) -> Any:
    try:
        return kind(os.getenv(name, default))
    except (TypeError, ValueError):
        return kind(default)


@dataclass(frozen=True)
class ToolBudgets:
    max_tool_calls: int = 18
    max_provider_requests: int = 12
    max_rounds: int = 3
    max_steps_per_round: int = 6
    max_invalid_actions: int = 3
    max_duplicate_attempts: int = 4
    max_total_seconds: float = 420.0
    model_time_fraction: float = 0.5  # share of the total time the model-driven loop may use; Python gap-fill needs the rest
    # Time the model loop may never consume. The deterministic fallback draws on it, so a run can only end
    # with zero records because providers failed, never because the model wasted the budget.
    fallback_reserve_seconds: float = 90.0
    provider_timeout_seconds: float = 45.0
    max_records: int = 60
    max_comparator_lookups: int = 2
    inspect_batch_size: int = 5

    @classmethod
    def from_env(cls) -> "ToolBudgets":
        return cls(
            max_tool_calls=_env_number("COSIN_AGENT1_MAX_TOOL_CALLS", cls.max_tool_calls, int),
            max_provider_requests=_env_number("COSIN_AGENT1_MAX_PROVIDER_REQUESTS", cls.max_provider_requests, int),
            max_rounds=_env_number("COSIN_AGENT1_MAX_ROUNDS", cls.max_rounds, int),
            max_steps_per_round=_env_number("COSIN_AGENT1_MAX_STEPS_PER_ROUND", cls.max_steps_per_round, int),
            max_total_seconds=_env_number("COSIN_AGENT1_MAX_SECONDS", cls.max_total_seconds, float),
            fallback_reserve_seconds=_env_number("COSIN_AGENT1_FALLBACK_RESERVE_SECONDS", cls.fallback_reserve_seconds, float),
            provider_timeout_seconds=_env_number("COSIN_AGENT1_PROVIDER_TIMEOUT_SECONDS", cls.provider_timeout_seconds, float),
        )


# ----------------------------------------------------------------------------
# Typed argument schemas (strict: unknown fields are rejected)
# ----------------------------------------------------------------------------
class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def _clean_text(value: str, *, minimum: int, maximum: int, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    text = " ".join(value.split())
    if _CONTROL.search(value):
        raise ValueError(f"{label} contains control characters")
    if not (minimum <= len(text) <= maximum):
        raise ValueError(f"{label} must be {minimum}-{maximum} characters")
    return text


class _LiteratureQuery(_Args):
    query: str
    max_results: int = Field(default=5, ge=1, le=10)
    purpose: Purpose = "direct"

    @field_validator("query")
    @classmethod
    def _query(cls, value: str) -> str:
        text = _clean_text(value, minimum=3, maximum=300, label="query")
        tokens = [t for t in re.findall(r"[a-z0-9][a-z0-9\-]+", text.casefold()) if t not in _STOP and t not in {"and", "or", "not"}]
        if not tokens:
            raise ValueError("query contains no searchable terms")
        return text


class PubMedSearchArgs(_LiteratureQuery):
    pass


class EuropePMCSearchArgs(_LiteratureQuery):
    pass


class PubMedFetchArgs(_Args):
    pmids: list[str] = Field(min_length=1, max_length=5)

    @field_validator("pmids")
    @classmethod
    def _ids(cls, value: list[str]) -> list[str]:
        cleaned = []
        for item in value:
            text = str(item).strip()
            if not re.fullmatch(r"\d{1,9}", text):
                raise ValueError(f"invalid PMID: {text[:20]!r}")
            cleaned.append(text)
        return list(dict.fromkeys(cleaned))


class EuropePMCFetchArgs(_Args):
    pmid: str | None = None
    pmcid: str | None = None
    include_full_text: bool = False

    @model_validator(mode="after")
    def _one_id(self) -> "EuropePMCFetchArgs":
        if self.pmid and not re.fullmatch(r"\d{1,9}", self.pmid.strip()):
            raise ValueError("invalid PMID")
        if self.pmcid and not re.fullmatch(r"PMC\d{4,10}", self.pmcid.strip(), re.IGNORECASE):
            raise ValueError("invalid PMCID")
        if not (self.pmid or self.pmcid):
            raise ValueError("provide pmid or pmcid")
        if self.include_full_text and not self.pmcid:
            raise ValueError("full text requires a pmcid")
        return self


class _CompoundArgs(_Args):
    compound: str
    role: Literal["requested", "comparator_context"] = "requested"
    justification: str = ""

    @field_validator("compound")
    @classmethod
    def _compound(cls, value: str) -> str:
        text = _clean_text(value, minimum=2, maximum=80, label="compound")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ,'()\-\[\]]*", text):
            raise ValueError("compound contains unsupported characters")
        return text

    @field_validator("justification")
    @classmethod
    def _justification(cls, value: str) -> str:
        return " ".join(str(value or "").split())[:300]


class PubChemIdentityArgs(_CompoundArgs):
    pass


class PubChemPropertiesArgs(_CompoundArgs):
    pass


class DailyMedArgs(_CompoundArgs):
    pass


class FdaIidArgs(_Args):
    terms: list[str] = Field(min_length=1, max_length=5)

    @field_validator("terms")
    @classmethod
    def _terms(cls, value: list[str]) -> list[str]:
        return [_clean_text(t, minimum=3, maximum=40, label="term") for t in value]


class KgSearchArgs(_Args):
    terms: list[str] = Field(min_length=1, max_length=5)
    max_nodes: int = Field(default=10, ge=1, le=15)

    @field_validator("terms")
    @classmethod
    def _terms(cls, value: list[str]) -> list[str]:
        return [_clean_text(t, minimum=2, maximum=60, label="term") for t in value]


class KgTraverseArgs(_Args):
    start: str
    max_depth: int = Field(default=1, ge=1, le=2)
    max_edges: int = Field(default=15, ge=1, le=25)

    @field_validator("start")
    @classmethod
    def _start(cls, value: str) -> str:
        return _clean_text(value, minimum=2, maximum=60, label="start")


class InspectRecordArgs(_Args):
    record_id: str = Field(min_length=3, max_length=80)
    max_chars: int = Field(default=1500, ge=200, le=4000)


class NoArgs(_Args):
    pass


# ----------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class ToolOutcome:
    sequence: int
    tool: str
    status: str  # OK | EMPTY | ERROR | TIMEOUT | REJECTED | DUPLICATE_SUPPRESSED | BUDGET_EXHAUSTED
    arguments: dict[str, Any]
    message: str = ""
    provider: str = ""
    provider_status: str = ""
    new_record_ids: tuple[str, ...] = ()
    record_ids: tuple[str, ...] = ()
    payload: dict[str, Any] = field(default_factory=dict)
    cache_hit: bool = False
    elapsed_ms: int = 0
    error: str | None = None
    error_details: dict[str, Any] = field(default_factory=dict)
    started_at: str = ""
    round_index: int = 0
    initiated_by: str = "model"
    run_id: str = ""

    @property
    def executed(self) -> bool:
        return self.status in {"OK", "EMPTY", "ERROR", "TIMEOUT"}

    def to_history(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence, "run_id": self.run_id, "round": self.round_index, "tool": self.tool,
            "arguments": self.arguments, "status": self.status, "provider": self.provider,
            "provider_status": self.provider_status, "record_ids": list(self.record_ids),
            "new_record_ids": list(self.new_record_ids), "cache_hit": self.cache_hit,
            "elapsed_ms": self.elapsed_ms, "error": self.error, "message": self.message,
            "error_details": self.error_details,
            "started_at": self.started_at, "initiated_by": self.initiated_by,
        }

    def to_model_view(self) -> dict[str, Any]:
        view = {"tool": self.tool, "status": self.status, "message": self.message[:300],
                "new_records": len(self.new_record_ids)}
        view.update(self.payload)
        return view


@dataclass
class _Handled:
    status: str
    provider: str = ""
    provider_status: str = ""
    records: list[SourceRecord] = field(default_factory=list)
    payload: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    error: str | None = None
    error_details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    signature: str
    args_model: type[_Args]
    handler: Callable[["ToolRuntime", Any, int], _Handled]
    uses_provider: bool = True


class ProviderConnectors:
    """Thin callables over the existing connectors. Injected in tests."""

    def __init__(
        self,
        *,
        pubmed_search: Callable[[str], Sequence[Any]],
        europepmc_search: Callable[[str], Sequence[Any]],
        lookup_compound: Callable[[str], dict[str, Any]],
        get_drug_label: Callable[[str], dict[str, Any]],
        search_inactive_ingredients: Callable[[list[str]], dict[str, Any]],
        europepmc_fulltext: Callable[[str], str | None],
    ) -> None:
        self.pubmed_search = pubmed_search
        self.europepmc_search = europepmc_search
        self.lookup_compound = lookup_compound
        self.get_drug_label = get_drug_label
        self.search_inactive_ingredients = search_inactive_ingredients
        self.europepmc_fulltext = europepmc_fulltext

    @classmethod
    def default(cls, literature_agent: Any) -> "ProviderConnectors":
        from agents.retrieval import dailymed_connector, fda_inactive_ingredients, pubchem_connector

        return cls(
            pubmed_search=lambda q: literature_agent._search_pubmed(q),
            europepmc_search=lambda q: literature_agent._search_europe_pmc(q),
            lookup_compound=lambda name: pubchem_connector.lookup_compound(name),
            get_drug_label=lambda name: dailymed_connector.get_drug_label(name),
            search_inactive_ingredients=lambda terms: fda_inactive_ingredients.search_inactive_ingredients(terms),
            europepmc_fulltext=lambda pmcid: fetch_europepmc_fulltext(literature_agent, pmcid),
        )


def fetch_europepmc_fulltext(literature_agent: Any, pmcid: str, *, max_chars: int = 4000, max_bytes: int = 2_000_000) -> str | None:
    """Fetch open-access full text from Europe PMC (fixed host, validated PMCID, bounded size)."""
    pmcid = pmcid.strip().upper()
    if not re.fullmatch(r"PMC\d{4,10}", pmcid):
        raise ValueError("invalid PMCID")
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
    response = literature_agent.session.get(url, timeout=literature_agent.timeout, stream=True)
    if response.status_code in {404, 403}:
        return None
    response.raise_for_status()
    raw = response.raw.read(max_bytes + 1, decode_content=True)
    if len(raw) > max_bytes:
        return None
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return None
    parts: list[str] = []
    for section in root.iter("sec"):
        title_node = section.find("title")
        title = " ".join("".join(title_node.itertext()).split()).casefold() if title_node is not None else ""
        if any(key in title for key in ("result", "conclusion", "discussion", "abstract")):
            parts.append(" ".join(" ".join("".join(p.itertext()).split()) for p in section.findall("p")))
    if not parts:
        parts = [" ".join(" ".join("".join(p.itertext()).split()) for p in root.iter("p"))]
    text = " ".join(part for part in parts if part).strip()
    return text[:max_chars] or None


# ----------------------------------------------------------------------------
# Runtime
# ----------------------------------------------------------------------------
def _signature(text: str) -> frozenset[str]:
    return frozenset(t for t in re.findall(r"[a-z0-9][a-z0-9\-]{2,}", text.casefold()) if t not in _STOP and t not in {"and", "not"})


class ToolRuntime:
    """Executes approved tools for exactly one research run."""

    def __init__(
        self,
        *,
        run_id: str,
        ctx: QueryContext,
        connectors: ProviderConnectors,
        budgets: ToolBudgets | None = None,
        kg_engine: KnowledgeGraphEngine | None = None,
        enable_kg: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not run_id:
            raise ValueError("a run_id is required")
        self.run_id = run_id
        self.ctx = ctx
        self.connectors = connectors
        self.budgets = budgets or ToolBudgets()
        self.kg = kg_engine if kg_engine is not None else KnowledgeGraphEngine(load_seed=True)
        self.enable_kg = enable_kg
        self._clock = clock
        self._started = clock()
        self._seq = count(1)
        self.history: list[ToolOutcome] = []
        self.records: dict[str, SourceRecord] = {}
        self._record_keys: dict[str, str] = {}
        self._extra_provenance: dict[str, list[dict[str, Any]]] = {}
        self._cache: dict[tuple[str, str], ToolOutcome] = {}
        # Elapsed seconds at which the fallback reserve was released; None while the model loop owns the clock.
        self._reserve_released_at: float | None = None
        self._signatures: dict[str, list[tuple[frozenset[str], int]]] = {}
        self.identity: dict[str, dict[str, Any]] = {}
        self.comparator_identity: dict[str, dict[str, Any]] = {}
        self.source_status: dict[str, str] = {}
        self.adapter_errors: dict[str, str] = {}
        self.provider_circuit_status: dict[str, str] = {}
        self._provider_connection_failures: dict[str, int] = {}
        self.graph_edges: dict[tuple[str, str, str, str], GraphEdge] = {}
        self.model_verdicts: dict[str, dict[str, Any]] = {}
        self.provider_requests = 0
        self.tool_calls_executed = 0
        self.duplicate_attempts = 0
        self.comparator_lookups = 0
        self.searches_done: set[str] = set()
        self.on_activity: Callable[[str], None] | None = None
        self.duplicates_dropped: list[dict[str, str]] = []
        self.registry = self._build_registry()

    # -- registry ----------------------------------------------------------------
    def _build_registry(self) -> dict[str, ToolSpec]:
        specs = [
            ToolSpec("pubmed_search", "Search PubMed literature (titles/abstracts). Use focused queries.",
                     "query:str(3-300), max_results:int(1-10), purpose:direct|baseline|modification|mechanism|endpoint|contradictory|comparative",
                     PubMedSearchArgs, ToolRuntime._pubmed_search),
            ToolSpec("pubmed_fetch_abstracts", "Fetch PubMed abstracts for specific PMIDs.",
                     "pmids:list[str](1-5 digits-only)", PubMedFetchArgs, ToolRuntime._pubmed_fetch),
            ToolSpec("europepmc_search", "Search Europe PMC literature (includes preprints and open-access articles).",
                     "query:str(3-300), max_results:int(1-10), purpose:...", EuropePMCSearchArgs, ToolRuntime._epmc_search),
            ToolSpec("europepmc_fetch_record", "Fetch a Europe PMC abstract and, if open access, full-text excerpts.",
                     "pmid:str? | pmcid:str?, include_full_text:bool (needs pmcid)", EuropePMCFetchArgs, ToolRuntime._epmc_fetch),
            ToolSpec("pubchem_identity_lookup", "Verify a compound identity in PubChem (CID, names, formula).",
                     "compound:str, role:requested|comparator_context, justification:str (required for comparator_context)",
                     PubChemIdentityArgs, ToolRuntime._pubchem_identity),
            ToolSpec("pubchem_properties", "Get molecular properties (formula, weight, SMILES, InChIKey) from PubChem.",
                     "compound:str, role:..., justification:str", PubChemPropertiesArgs, ToolRuntime._pubchem_properties),
            ToolSpec("dailymed_label", "Search/retrieve an FDA DailyMed drug label (indications, warnings).",
                     "compound:str, role:..., justification:str", DailyMedArgs, ToolRuntime._dailymed),
            ToolSpec("fda_iid_lookup", "Look up FDA inactive ingredients (only when excipient/formulation info is requested).",
                     "terms:list[str](1-5)", FdaIidArgs, ToolRuntime._fda_iid),
            ToolSpec("knowledge_graph_search", "Search the run knowledge graph for entities (hints only, never evidence).",
                     "terms:list[str](1-5), max_nodes:int(1-15)", KgSearchArgs, ToolRuntime._kg_search, uses_provider=False),
            ToolSpec("knowledge_graph_traverse", "Traverse graph neighbours of an entity to suggest search terms.",
                     "start:str, max_depth:int(1-2), max_edges:int(1-25)", KgTraverseArgs, ToolRuntime._kg_traverse, uses_provider=False),
            ToolSpec("inspect_evidence_record", "Read one retrieved record (text excerpt and provenance).",
                     "record_id:str, max_chars:int(200-4000)", InspectRecordArgs, ToolRuntime._inspect, uses_provider=False),
            ToolSpec("deduplicate_evidence", "Report/merge duplicate records and normalise the evidence set.",
                     "(no arguments)", NoArgs, ToolRuntime._dedupe, uses_provider=False),
            ToolSpec("assess_evidence_coverage", "Run the deterministic coverage check and list missing evidence.",
                     "(no arguments)", NoArgs, ToolRuntime._coverage, uses_provider=False),
        ]
        if not self.enable_kg:
            specs = [s for s in specs if not s.name.startswith("knowledge_graph_")]
        return {spec.name: spec for spec in specs}

    def catalog(self) -> list[dict[str, str]]:
        return [{"name": s.name, "use": s.description, "arguments": s.signature} for s in self.registry.values()]

    # -- budgets -------------------------------------------------------------------
    def elapsed_seconds(self) -> float:
        return self._clock() - self._started

    def deadline_seconds(self) -> float:
        """The stage's current wall-clock ceiling.

        Before the reserve is released the ceiling excludes it, so the model loop cannot spend it. Releasing
        the reserve guarantees the fallback that slice even if the model overran its own share.
        """
        if self._reserve_released_at is None:
            return max(0.0, self.budgets.max_total_seconds - self.budgets.fallback_reserve_seconds)
        return max(self.budgets.max_total_seconds,
                   self._reserve_released_at + self.budgets.fallback_reserve_seconds)

    def release_fallback_reserve(self) -> None:
        """Hand the reserved window to the deterministic fallback. Idempotent."""
        if self._reserve_released_at is None:
            self._reserve_released_at = self.elapsed_seconds()

    def time_remaining(self) -> float:
        return max(0.0, self.deadline_seconds() - self.elapsed_seconds())

    def budget_state(self) -> dict[str, Any]:
        return {
            "tool_calls_left": max(0, self.budgets.max_tool_calls - self.tool_calls_executed),
            "provider_requests_left": max(0, self.budgets.max_provider_requests - self.provider_requests),
            "seconds_left": round(self.time_remaining()),
        }

    def hard_exhausted(self) -> bool:
        """Resource budgets only. Python-initiated searches ignore the model's own misbehaviour counters."""
        return (self.tool_calls_executed >= self.budgets.max_tool_calls
                or self.provider_requests >= self.budgets.max_provider_requests
                or self.time_remaining() <= 0.0)

    def exhausted(self) -> bool:
        """The model loop stops here: resource budgets or too many duplicate attempts."""
        return self.hard_exhausted() or self.duplicate_attempts >= self.budgets.max_duplicate_attempts

    def retryable_connection_failure(self, outcome: ToolOutcome) -> bool:
        """The existing one-shot fallback retry is limited to connection failures."""
        provider = outcome.provider
        return bool(
            outcome.status in {"ERROR", "TIMEOUT"}
            and str(outcome.error or "").casefold() in _CIRCUIT_CONNECTION_ERRORS
            and provider
            and self.provider_circuit_status.get(provider) != "OPEN"
        )

    # -- execution -------------------------------------------------------------------
    def execute(self, name: str, raw_arguments: Any, *, round_index: int = 0, initiated_by: str = "model",
                run_id: str | None = None) -> ToolOutcome:
        sequence = next(self._seq)
        started_at = datetime.now(timezone.utc).isoformat()
        safe_args = raw_arguments if isinstance(raw_arguments, dict) else {}

        def finish(status: str, message: str, *, spec: ToolSpec | None = None, error: str | None = None,
                   args: dict[str, Any] | None = None, error_details: dict[str, Any] | None = None,
                   **extra: Any) -> ToolOutcome:
            outcome = ToolOutcome(
                sequence=sequence, tool=name, status=status, arguments=json.loads(json.dumps(args if args is not None else safe_args, default=str)),
                message=message, error=error, started_at=started_at, round_index=round_index,
                initiated_by=initiated_by, run_id=self.run_id, error_details=error_details or {}, **extra,
            )
            self.history.append(outcome)
            return outcome

        if run_id is not None and run_id != self.run_id:
            return finish("REJECTED", "CROSS_RUN_CALL: the call is bound to a different research run.", error="CROSS_RUN_CALL")
        spec = self.registry.get(name)
        if spec is None:
            return finish("REJECTED", f"UNKNOWN_TOOL: '{str(name)[:60]}' is not a registered tool.", error="UNKNOWN_TOOL")
        if not isinstance(raw_arguments, dict):
            return finish("REJECTED", "MALFORMED_ARGUMENTS: arguments must be a JSON object.", error="MALFORMED_ARGUMENTS")

        allowed = set(spec.args_model.model_fields)
        pruned = {k: v for k, v in raw_arguments.items()
                  if k in allowed and v not in (None, "", [], {})}
        stray = {k: v for k, v in raw_arguments.items() if k not in allowed and v not in (None, "", [], {}, 0, False)}
        if stray:
            return finish("REJECTED", f"MALFORMED_ARGUMENTS: unexpected argument(s) {sorted(stray)[:4]} for {name}.",
                          error="MALFORMED_ARGUMENTS", args=pruned)
        try:
            args = spec.args_model.model_validate(pruned)
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(p) for p in first.get("loc", ())) or "arguments"
            return finish("REJECTED", f"INVALID_ARGUMENTS: {where}: {str(first.get('msg', 'invalid'))[:160]}",
                          error="INVALID_ARGUMENTS", args=pruned)
        normalized_args = json.loads(args.model_dump_json())

        policy_error = self._policy(spec, args)
        if policy_error:
            return finish("REJECTED", policy_error, error=policy_error.split(":", 1)[0], args=normalized_args)

        cache_key = (name, json.dumps(normalized_args, sort_keys=True).casefold())
        duplicate_of = self._duplicate_of(spec, args, cache_key)
        if duplicate_of is not None:
            self.duplicate_attempts += 1
            return finish(
                "DUPLICATE_SUPPRESSED",
                f"Duplicate of call #{duplicate_of.sequence}; not executed again. Choose a different query or tool.",
                args=normalized_args, cache_hit=True, record_ids=duplicate_of.record_ids,
                provider=duplicate_of.provider, provider_status=duplicate_of.provider_status,
            )

        provider = _TOOL_PROVIDER.get(name, "") if spec.uses_provider else ""
        if provider and self.provider_circuit_status.get(provider) == "OPEN":
            return finish(
                "CIRCUIT_OPEN",
                f"{provider} circuit is open after repeated connection failures; no request was sent. A new research run starts a fresh provider probe.",
                args=normalized_args, provider=provider, provider_status="CIRCUIT_OPEN", error="CIRCUIT_OPEN",
            )

        if self.time_remaining() <= 0 or self.tool_calls_executed >= self.budgets.max_tool_calls or (
                spec.uses_provider and self.provider_requests >= self.budgets.max_provider_requests):
            return finish("BUDGET_EXHAUSTED", "Tool-call, provider-request or time budget is exhausted.",
                          error="BUDGET_EXHAUSTED", args=normalized_args)

        self.tool_calls_executed += 1
        if self.on_activity:
            self.on_activity(name)
        if spec.uses_provider:
            self.provider_requests += 1
        began = time.perf_counter()
        try:
            handled = self._run_with_timeout(spec, args, sequence)
        except requests.ConnectTimeout as exc:
            handled = _Handled("TIMEOUT", provider=_TOOL_PROVIDER.get(name, ""), provider_status="TIMEOUT",
                               error=type(exc).__name__, message=f"{name} could not connect before timeout.",
                               error_details=provider_exception_details(exc))
        except (FutureTimeout, requests.Timeout) as exc:
            handled = _Handled("TIMEOUT", provider=_TOOL_PROVIDER.get(name, ""), provider_status="TIMEOUT", error="TIMEOUT",
                               message=f"{name} timed out (limit {self.budgets.provider_timeout_seconds:.0f}s).",
                               error_details=provider_exception_details(exc))
        except Exception as exc:  # provider failure is recorded, never raised into the loop
            handled = _Handled("ERROR", provider=_TOOL_PROVIDER.get(name, ""), provider_status="ERROR",
                               error=type(exc).__name__, message=f"{name} failed: {type(exc).__name__}.",
                               error_details=provider_exception_details(exc))
        elapsed = round((time.perf_counter() - began) * 1000)

        new_ids: list[str] = []
        all_ids: list[str] = []
        for record in handled.records:
            record_id, is_new = self._register(record, tool=name, sequence=sequence, args=normalized_args)
            if not record_id:
                continue
            all_ids.append(record_id)
            if is_new:
                new_ids.append(record_id)
        if new_ids:
            self.kg.ingest_source_records([self.records[i] for i in new_ids], list(self.ctx.compounds))
        if handled.provider:
            self._note_provider(handled.provider, handled.provider_status or handled.status, handled.error)
            self._observe_provider_connection(handled.provider, handled.status, handled.error)
        purpose = normalized_args.get("purpose")
        if purpose and handled.status in {"OK", "EMPTY"}:
            self.searches_done.add(str(purpose))
        status = handled.status
        outcome = finish(
            status, handled.message, args=normalized_args, provider=handled.provider,
            provider_status=handled.provider_status or status, new_record_ids=tuple(new_ids),
            record_ids=tuple(dict.fromkeys(all_ids)), payload=self._bounded_payload(handled.payload),
            elapsed_ms=elapsed, error=handled.error, error_details=handled.error_details,
        )
        if status in {"OK", "EMPTY"}:
            self._cache[cache_key] = outcome
            if "query" in normalized_args:
                self._signatures.setdefault(name, []).append((_signature(str(normalized_args["query"])), outcome.sequence))
        return outcome

    def _observe_provider_connection(self, provider: str, status: str, error: str | None) -> None:
        """Open this run's provider circuit only after repeated connection-level failures.

        HTTP/auth/rate-limit/format errors are deliberately excluded. A success or
        any response from the provider resets the consecutive connection-failure
        count. Network errors are never entered into the successful-result cache.
        """
        error_name = str(error or "").casefold()
        if status in {"OK", "EMPTY"}:
            self._provider_connection_failures[provider] = 0
            self.provider_circuit_status[provider] = "CLOSED"
            return
        if status in {"ERROR", "TIMEOUT"} and error_name in _CIRCUIT_CONNECTION_ERRORS:
            failures = self._provider_connection_failures.get(provider, 0) + 1
            self._provider_connection_failures[provider] = failures
            self.provider_circuit_status[provider] = (
                "OPEN" if failures >= _CIRCUIT_FAILURE_THRESHOLD else "CLOSED"
            )
            return
        # An HTTP response that is unauthorized, rate-limited, malformed, or
        # otherwise rejected demonstrates connectivity and should not trip the
        # connection circuit.
        self._provider_connection_failures[provider] = 0
        self.provider_circuit_status[provider] = "CLOSED"

    def _run_with_timeout(self, spec: ToolSpec, args: Any, sequence: int) -> _Handled:
        if not spec.uses_provider:
            return spec.handler(self, args, sequence)
        timeout = min(self.budgets.provider_timeout_seconds, max(1.0, self.time_remaining()))
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"agent1-{spec.name}")
        future = pool.submit(spec.handler, self, args, sequence)
        try:
            return future.result(timeout=timeout)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _bounded_payload(payload: dict[str, Any], limit: int = 6000) -> dict[str, Any]:
        text = json.dumps(payload, default=str)
        if len(text) <= limit:
            return payload
        return {"truncated": True, "summary": text[:limit]}

    def _duplicate_of(self, spec: ToolSpec, args: Any, cache_key: tuple[str, str]) -> ToolOutcome | None:
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        query = getattr(args, "query", None)
        if query:
            signature = _signature(query)
            for earlier, sequence in self._signatures.get(spec.name, []):
                if earlier == signature:
                    return next(o for o in self.history if o.sequence == sequence)
        return None

    # -- policy: compound isolation and justification --------------------------------
    def _compound_key(self, name: str) -> str | None:
        folded = name.casefold()
        for compound, aliases in self.ctx.aliases.items():
            if folded == compound.casefold() or folded in aliases:
                return compound
        return None

    def _policy(self, spec: ToolSpec, args: Any) -> str | None:
        if (self.ctx.trial and isinstance(args, _LiteratureQuery)
                and not self.ctx.trial.matches(args.query, self.ctx.compounds)):
            return "TRIAL_SCOPE_MISSING: retain the trial name, requested compound, endpoint and placebo arm."
        if (self.ctx.trial and isinstance(args, _LiteratureQuery) and args.purpose == "contradictory"
                and not re.search(r"\b(?:no|not|without|null|failed|unchanged)\b", args.query, re.I)):
            return "TRIAL_SCOPE_MISSING: a counter-search must include terms for opposing findings."
        if spec.name == "fda_iid_lookup" and not self.ctx.needs_excipient:
            return "TOOL_NOT_JUSTIFIED: excipient/formulation information was not requested by the research question."
        role = getattr(args, "role", None)
        if role is None:
            return None
        compound = getattr(args, "compound")
        key = self._compound_key(compound)
        if role == "requested":
            if key is None:
                return (f"COMPOUND_NOT_REQUESTED: '{compound}' is not a requested compound or verified synonym "
                        "(requested: " + ", ".join(self.ctx.compounds) + "). Use role=comparator_context with a justification "
                        "only for a comparison the question justifies.")
            return None
        if key is not None:
            return "COMPARATOR_IS_REQUESTED: use role=requested for the user's own compounds."
        if not self.ctx.allow_comparator_context:
            return "COMPARATOR_NOT_JUSTIFIED: this question does not call for comparator compounds."
        if len(getattr(args, "justification", "")) < 12:
            return "COMPARATOR_NOT_JUSTIFIED: provide a justification tied to the scientific question."
        if self.comparator_lookups >= self.budgets.max_comparator_lookups:
            return "COMPARATOR_LIMIT: comparator lookups are exhausted for this run."
        return None

    # -- record registry ---------------------------------------------------------------
    @staticmethod
    def _keys(record: SourceRecord) -> list[str]:
        keys = []
        if record.pmid:
            keys.append(f"pmid:{record.pmid}")
        if record.pmc_id:
            keys.append(f"pmcid:{record.pmc_id.upper()}")
        if record.doi:
            keys.append(f"doi:{record.doi.casefold()}")
        if record.spl_setid:
            keys.append(f"spl:{record.spl_setid}:{record.content_hash}")
        if record.content_hash:
            keys.append(f"hash:{record.content_hash}")
        if record.title:
            keys.append(f"title:{record.provider}:{record.title.casefold().strip()}")
        return keys

    def _register(self, record: SourceRecord, *, tool: str, sequence: int, args: Mapping[str, Any]) -> tuple[str, bool]:
        for key in self._keys(record):
            existing = self._record_keys.get(key)
            if existing:
                self._extra_provenance.setdefault(existing, []).append(
                    {"tool": tool, "sequence": sequence, "query": args.get("query") or args.get("compound") or ""})
                self.duplicates_dropped.append({"kept": existing, "dropped_title": record.title[:80], "key": key})
                return existing, False
        if len(self.records) >= self.budgets.max_records:
            # A dropped record cannot be attributed to an unrelated earlier call.
            return "", False
        record = replace(
            record, run_id=self.run_id, retrieval_agent="agent1",
            evidence_tier=_PURPOSE_TIER.get(str(args.get("purpose") or ""), record.evidence_tier),
            metadata={**record.metadata, "tool": tool, "tool_call_sequence": sequence, "agent1_run_id": self.run_id,
                      "query": args.get("query") or args.get("compound") or args.get("start") or "",
                      "retrieval_purpose": args.get("purpose") or ""},
        )
        record = replace(record, relevance_category=classify_record(record, self.ctx))
        if self.ctx.trial and record.relevance_category == "EXACT_DIRECT_EVIDENCE":
            record = replace(record, evidence_directness="direct_experimental",
                             study_type="Randomized placebo comparison", experimental_model="Randomized trial")
        self.records[record.record_id] = record
        for key in self._keys(record):
            self._record_keys[key] = record.record_id
        return record.record_id, True

    def reclassify(self) -> None:
        """Recompute categories: deterministic rules first, then any model demotion (never a promotion)."""
        for record_id, record in list(self.records.items()):
            verdict = (self.model_verdicts.get(record_id) or {}).get("relevance")
            category = apply_model_verdict(classify_record(record, self.ctx), verdict, record)
            if self.ctx.trial and category != "EXACT_DIRECT_EVIDENCE" and record.provider in LITERATURE_PROVIDERS:
                record = replace(record, evidence_directness="unknown")
            self.records[record_id] = replace(record, relevance_category=category)

    def _note_provider(self, provider: str, status: str, error: str | None) -> None:
        rank = {"AVAILABLE": 3, "EMPTY_RESULTS": 2, "NOT_FOUND": 2, "TIMEOUT": 1, "ERROR": 1}
        mapped = {"OK": "AVAILABLE", "EMPTY": "EMPTY_RESULTS"}.get(status, status)
        if rank.get(mapped, 0) >= rank.get(self.source_status.get(provider, ""), 0):
            self.source_status[provider] = mapped
        if mapped in {"ERROR", "TIMEOUT"} and error:
            self.adapter_errors[provider] = error

    # -- provider-facing conversion ------------------------------------------------------
    def _owner_of(self, text: str) -> str:
        folded = text.casefold()
        for compound, aliases in self.ctx.aliases.items():
            if any(re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", folded) for a in aliases):
                return compound
        return ""

    def _literature_records(self, found: Sequence[Any], provider: str, args: Any, limit: int) -> list[SourceRecord]:
        from agents.knowledge_agent import KnowledgeAgent

        records: list[SourceRecord] = []
        for rec in list(found)[:limit]:
            body = rec.abstract or f"{rec.title} ({rec.journal}, {rec.year})."
            stance, model, directness = KnowledgeAgent._classify_stance_and_model(body, provider)
            if self.ctx.trial:
                # Abstract-wide cue words can describe an entirely different outcome.
                stance, directness = "neutral", "unknown"
            records.append(make_source_record(
                provider=provider, source_url=rec.source_url, title=rec.title, content=body,
                compound_name=self._owner_of(f"{rec.title} {body}"), pmid=rec.pmid or None, pmc_id=rec.pmcid or None,
                doi=rec.doi or None, evidence_tier=_PURPOSE_TIER.get(getattr(args, "purpose", "direct"), "direct_hypothesis"),
                evidence_directness=directness, stance=stance, experimental_model=model,
                publication_date=rec.year or None, original_source_id=getattr(rec, "source_id", "") or "",
                max_content_chars=12000,
                run_id=self.run_id,
                metadata={"authors": list(rec.authors[:5]), "year": rec.year, "journal": rec.journal,
                          "abstract_available": bool((rec.abstract or "").strip())},
            ))
        return records

    def _digest(self, record: SourceRecord, *, chars: int = 240) -> dict[str, Any]:
        return {
            "record_id": record.record_id, "provider": record.provider, "title": record.title[:150],
            "pmid": record.pmid, "year": record.metadata.get("year"),
            "snippet": record.content[:chars], "rule_based_category": record.relevance_category,
        }

    # -- tool handlers -------------------------------------------------------------------
    def _literature_search(self, searcher: Callable[[str], Sequence[Any]], provider: str, args: Any) -> _Handled:
        found = list(searcher(args.query))
        records = self._literature_records(found, provider, args, args.max_results)
        if not records:
            return _Handled("EMPTY", provider=provider, provider_status="EMPTY_RESULTS",
                            message=f"{provider} returned no records for this query.", payload={"records": []})
        return _Handled("OK", provider=provider, provider_status="AVAILABLE", records=records,
                        message=f"{provider} returned {len(records)} record(s).",
                        payload={"records": [self._digest(r) for r in records]})

    def _pubmed_search(self, args: PubMedSearchArgs, sequence: int) -> _Handled:
        return self._literature_search(self.connectors.pubmed_search, "pubmed", args)

    def _epmc_search(self, args: EuropePMCSearchArgs, sequence: int) -> _Handled:
        return self._literature_search(self.connectors.europepmc_search, "europepmc", args)

    def _pubmed_fetch(self, args: PubMedFetchArgs, sequence: int) -> _Handled:
        # PubMed's [uid] field search returns exactly the requested articles through the
        # existing search connector, so no second PubMed implementation is needed.
        records: list[SourceRecord] = []
        for pmid in args.pmids:
            found = [r for r in self.connectors.pubmed_search(f"{pmid}[uid]") if str(r.pmid) == pmid]
            records.extend(self._literature_records(found, "pubmed", args, 1))
        if not records:
            return _Handled("EMPTY", provider="pubmed", provider_status="EMPTY_RESULTS",
                            message="No PubMed article was returned for these PMIDs.", payload={"records": []})
        return _Handled("OK", provider="pubmed", provider_status="AVAILABLE", records=records,
                        message=f"Fetched {len(records)} article(s).", payload={"records": [self._digest(r) for r in records]})

    def _epmc_fetch(self, args: EuropePMCFetchArgs, sequence: int) -> _Handled:
        query = f"EXT_ID:{args.pmid.strip()} AND SRC:MED" if args.pmid else f"PMCID:{args.pmcid.strip().upper()}"
        found = list(self.connectors.europepmc_search(query))
        wanted = [r for r in found if (args.pmid and str(r.pmid) == args.pmid.strip())
                  or (args.pmcid and str(r.pmcid).upper() == args.pmcid.strip().upper())] or []
        records = self._literature_records(wanted, "europepmc", args, 1)
        note = ""
        if args.include_full_text and args.pmcid:
            text = self.connectors.europepmc_fulltext(args.pmcid.strip().upper())
            if text and records:
                records = [replace(records[0], content=text[:4000], content_hash=compute_content_hash(text[:4000]),
                                   document_location="full_text",
                                   metadata={**records[0].metadata, "full_text": True, "abstract_available": True})]
                note = " Full-text excerpt attached."
            elif not text:
                note = " Full text is not available for this article."
        if not records:
            return _Handled("EMPTY", provider="europepmc", provider_status="EMPTY_RESULTS",
                            message="Europe PMC returned no matching record." + note, payload={"records": []})
        return _Handled("OK", provider="europepmc", provider_status="AVAILABLE", records=records,
                        message="Europe PMC record retrieved." + note, payload={"records": [self._digest(r) for r in records]})

    def _identity(self, name: str, role: str) -> tuple[dict[str, Any], list[SourceRecord]]:
        from agents.retrieval.pubchem_connector import pubchem_to_source_records

        data = self.connectors.lookup_compound(name)
        if role == "comparator_context":
            self.comparator_lookups += 1
        records = pubchem_to_source_records(data) if data.get("found") else []
        if role == "comparator_context":
            records = [replace(r, metadata={**r.metadata, "comparator_context": True}, evidence_tier="related_work")
                       for r in records]
            self.comparator_identity[name.casefold()] = {"pubchem": data}
        else:
            key = self._compound_key(name) or name
            self.identity.setdefault(key, {})["pubchem"] = data
        return data, records

    def _pubchem_status(self, data: dict[str, Any]) -> tuple[str, str]:
        if data.get("found"):
            return "OK", "AVAILABLE"
        status = str(data.get("status") or "NOT_FOUND").upper()
        return {"NOT_FOUND": ("EMPTY", "NOT_FOUND"), "TIMEOUT": ("TIMEOUT", "TIMEOUT"),
                "ERROR": ("ERROR", "ERROR")}.get(status, ("EMPTY", status))

    def _pubchem_identity(self, args: PubChemIdentityArgs, sequence: int) -> _Handled:
        data, records = self._identity(args.compound, args.role)
        status, provider_status = self._pubchem_status(data)
        payload = {"found": bool(data.get("found")), "cid": data.get("cid"), "iupac_name": data.get("iupac_name"),
                   "molecular_formula": data.get("molecular_formula"), "synonyms": list(data.get("synonyms") or [])[:8],
                   "role": args.role}
        return _Handled(status, provider="pubchem", provider_status=provider_status, records=records, payload=payload,
                        message=f"PubChem identity: {provider_status}.",
                        error=(next(iter(data.get("error_details", {}).get("exception_chain", [])), data.get("error"))
                               if status in {"ERROR", "TIMEOUT"} else None),
                        error_details=dict(data.get("error_details") or {}))

    def _pubchem_properties(self, args: PubChemPropertiesArgs, sequence: int) -> _Handled:
        data, records = self._identity(args.compound, args.role)
        status, provider_status = self._pubchem_status(data)
        keys = ("molecular_formula", "molecular_weight", "canonical_smiles", "inchikey", "xlogp", "tpsa", "cid")
        return _Handled(status, provider="pubchem", provider_status=provider_status, records=records,
                        payload={k: data.get(k) for k in keys}, message=f"PubChem properties: {provider_status}.",
                        error=(next(iter(data.get("error_details", {}).get("exception_chain", [])), data.get("error"))
                               if status in {"ERROR", "TIMEOUT"} else None),
                        error_details=dict(data.get("error_details") or {}))

    def _dailymed(self, args: DailyMedArgs, sequence: int) -> _Handled:
        from agents.retrieval.dailymed_connector import dailymed_to_source_records

        data = self.connectors.get_drug_label(args.compound)
        if args.role == "comparator_context":
            self.comparator_lookups += 1
        label_status = str(data.get("label_status") or "NOT_FOUND").upper()
        records = dailymed_to_source_records(data) if label_status == "AVAILABLE" else []
        if args.role == "comparator_context":
            records = [replace(r, metadata={**r.metadata, "comparator_context": True}, evidence_tier="related_work") for r in records]
            self.comparator_identity.setdefault(args.compound.casefold(), {})["dailymed"] = data
        else:
            self.identity.setdefault(self._compound_key(args.compound) or args.compound, {})["dailymed"] = data
        status = {"AVAILABLE": "OK", "ERROR": "ERROR", "TIMEOUT": "TIMEOUT"}.get(label_status, "EMPTY")
        sections = data.get("sections") or {}
        return _Handled(status, provider="dailymed", provider_status=label_status, records=records,
                        payload={"label_status": label_status, "title": str(data.get("title") or "")[:160],
                                 "sections": sorted(sections)[:8], "role": args.role},
                        message=f"DailyMed label: {label_status}.",
                        error=(next(iter(data.get("error_details", {}).get("exception_chain", [])), label_status)
                               if status in {"ERROR", "TIMEOUT"} else None),
                        error_details=dict(data.get("error_details") or {}))

    def _fda_iid(self, args: FdaIidArgs, sequence: int) -> _Handled:
        from agents.retrieval.fda_inactive_ingredients import fda_iid_to_source_records

        data = self.connectors.search_inactive_ingredients(list(args.terms))
        provider_status = str(data.get("status") or "UNAVAILABLE").upper()
        records = fda_iid_to_source_records(data, self.ctx.compounds[0] if self.ctx.compounds else "") if provider_status == "AVAILABLE" else []
        status = {"AVAILABLE": "OK", "ERROR": "ERROR"}.get(provider_status, "EMPTY")
        return _Handled(status, provider="fda_inactive", provider_status=provider_status, records=records,
                        payload={"matches": len(data.get("matches") or [])}, message=str(data.get("message") or "")[:200],
                        error=str(data.get("message") or "")[:120] if status == "ERROR" else None)

    # -- knowledge graph tools (hints; never records) -----------------------------------------
    def _kg_find(self, text: str) -> list[str]:
        folded = text.casefold()
        exact = [n for n, d in self.kg.graph.nodes(data=True) if str(d.get("label", "")).casefold() == folded]
        return exact or [n for n, d in self.kg.graph.nodes(data=True) if folded in str(d.get("label", "")).casefold()]

    def _kg_search(self, args: KgSearchArgs, sequence: int) -> _Handled:
        nodes: list[dict[str, Any]] = []
        for term in args.terms:
            for node_id in self._kg_find(term):
                data = self.kg.graph.nodes[node_id]
                nodes.append({"label": data.get("label"), "type": data.get("node_type"), "degree": self.kg.graph.degree(node_id)})
        unique = list({(n["label"], n["type"]): n for n in nodes}.values())[:args.max_nodes]
        return _Handled("OK" if unique else "EMPTY", provider="knowledge_graph",
                        provider_status="AVAILABLE" if unique else "EMPTY_RESULTS",
                        payload={"nodes": unique, "note": "graph entities are hints, not evidence and not requested compounds"},
                        message=f"{len(unique)} graph node(s) matched.")

    def _kg_traverse(self, args: KgTraverseArgs, sequence: int) -> _Handled:
        starts = self._kg_find(args.start)[:3]
        if not starts:
            return _Handled("EMPTY", provider="knowledge_graph", provider_status="EMPTY_RESULTS",
                            message="No graph entity matched the start label.", payload={"edges": []})
        undirected = self.kg.graph.to_undirected(as_view=True)
        seen, frontier, edges = set(starts), list(starts), []
        for _ in range(args.max_depth):
            following: list[str] = []
            for node in frontier:
                for neighbour in undirected.neighbors(node):
                    if neighbour not in seen:
                        seen.add(neighbour)
                        following.append(neighbour)
            frontier = following
        suggestions: list[str] = []
        for u, v, data in self.kg.graph.edges(data=True):
            if u in seen and v in seen and len(edges) < args.max_edges:
                edge = {"from": self.kg.graph.nodes[u].get("label"), "relation": data.get("relation"),
                        "to": self.kg.graph.nodes[v].get("label"), "source_id": data.get("source_id"),
                        "source_url": data.get("source_url"), "verification_status": data.get("verification_status"),
                        "evidence_type": data.get("evidence_type")}
                edges.append(edge)
                try:
                    graph_edge = GraphEdge(**{k: data[k] for k in GraphEdge.__dataclass_fields__ if k in data})
                    self.graph_edges[(graph_edge.subject, graph_edge.relation, graph_edge.object, graph_edge.source_id)] = graph_edge
                except TypeError:
                    pass
        for node in seen:
            data = self.kg.graph.nodes[node]
            if data.get("node_type") in {"target", "pathway", "endpoint"}:
                suggestions.append(str(data.get("label")))
        return _Handled("OK" if edges else "EMPTY", provider="knowledge_graph",
                        provider_status="AVAILABLE" if edges else "EMPTY_RESULTS",
                        payload={"edges": edges, "suggested_search_terms": sorted(set(suggestions))[:8],
                                 "note": "graph entities are hints, not evidence and not requested compounds"},
                        message=f"{len(edges)} graph edge(s) with provenance.")

    # -- local evidence tools ---------------------------------------------------------------------
    def _inspect(self, args: InspectRecordArgs, sequence: int) -> _Handled:
        record = self.records.get(args.record_id)
        if record is None:
            return _Handled("ERROR", error="UNKNOWN_RECORD_ID",
                            message=f"UNKNOWN_RECORD_ID: '{args.record_id[:40]}' is not a record of this run.")
        return _Handled("OK", payload={
            "record_id": record.record_id, "provider": record.provider, "title": record.title,
            "pmid": record.pmid, "pmcid": record.pmc_id, "doi": record.doi, "source_url": record.source_url,
            "text": record.content[:args.max_chars], "rule_based_category": record.relevance_category,
            "model_assessment": self.model_verdicts.get(record.record_id), "experimental_model": record.experimental_model,
        }, message="Record read.")

    def _dedupe(self, args: NoArgs, sequence: int) -> _Handled:
        return _Handled("OK", payload={
            "records": len(self.records), "duplicates_merged": len(self.duplicates_dropped),
            "recent": self.duplicates_dropped[-5:]},
            message="Records are normalised and de-duplicated on insertion by PMID, PMCID, DOI, content hash and title.")

    def _coverage(self, args: NoArgs, sequence: int) -> _Handled:
        report = self.coverage_report()
        return _Handled("OK", payload={
            "sufficiency": report.coverage.sufficiency_status, "requirements": report.coverage.requirement_status,
            "gaps": list(report.gaps)[:8], "searchable_categories": list(report.actionable),
            "note": "computed by deterministic Python rules; the model cannot change it"},
            message="Coverage assessed by Python.")

    def coverage_report(self, *, graph_fallback_triggered: bool | None = None):
        used_kg = any(o.tool.startswith("knowledge_graph_") and o.executed for o in self.history)
        return evaluate_coverage(
            list(self.records.values()), self.ctx, identity=self.identity,
            searches_done=self.searches_done,
            graph_fallback_triggered=used_kg if graph_fallback_triggered is None else graph_fallback_triggered,
        )

    # -- exports -------------------------------------------------------------------------------------
    def provider_timings(self) -> list[dict[str, Any]]:
        timings = []
        for outcome in self.history:
            if not outcome.executed or not outcome.provider:
                continue
            timings.append({
                "sequence": outcome.sequence, "provider": outcome.provider, "operation": outcome.tool,
                "query": str(outcome.arguments.get("query") or outcome.arguments.get("compound") or "")[:300],
                "elapsed_ms": outcome.elapsed_ms, "outcome": outcome.provider_status or outcome.status,
                "record_count": len(outcome.record_ids), "adapter_call_count": 1, "retry_count": 0,
                "execution_mode": "MODEL_SELECTED_TOOL" if outcome.initiated_by == "model" else "CONTROLLER_SELECTED_TOOL",
            })
        return timings

    def final_records(self) -> list[SourceRecord]:
        merged: list[SourceRecord] = []
        for record_id, record in self.records.items():
            extra = self._extra_provenance.get(record_id)
            if extra:
                record = replace(record, metadata={**record.metadata, "also_found_by": list(extra)})
            if record.run_id != self.run_id:
                raise ValueError("cross-run record rejected at finalization")
            merged.append(record)
        return merged
