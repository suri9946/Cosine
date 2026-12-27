"""Ordered multi-agent orchestration with Workflow A (Assistant) & Workflow B (Investigation)."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from agents.agent0_router import ROUTER_VERSION, WORKFLOW_A, route_query
from agents.agent1_research_agent import AGENT1_PROMPT_VERSION, ToolUsingResearchAgent
from agents.agent1_tools import TOOL_REGISTRY_VERSION, ToolBudgets
from agents.contracts import Agent3Input, Agent4Input
from agents.chemistry_pharmacology_agent import AGENT2_PROMPT_VERSION, ChemistryPharmacologyAgent, InterpretationResult
from agents.judge_agent import JUDGE_PROMPT_VERSION, JudgeAgent, RS_METHOD_VERSION
from agents.knowledge_agent import KnowledgeAgent
from agents.retrieval.question_focus import FOCUSED_LOOKUPS, format_lookup
from agents.literature_verification_agent import LiteratureVerificationAgent
from agents.model_runtime import ChemLLMRuntime, SerializedOllamaClient
from agents.retrieval.source_record import (
    EvidenceCoverage,
    EvidencePackage,
    SourceRecord,
    canonical_evidence_dict,
    package_for_interpretation,
    verify_frozen,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _plain(value: Any) -> Any:
    if is_dataclass(value):
        return {item.name: _plain(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if hasattr(value, "__dict__"):
        return {str(key): _plain(item) for key, item in vars(value).items()
                if not str(key).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _config_value(value: Any, name: str, default: Any = None) -> Any:
    """Keep experiment metadata JSON-safe when tests inject dynamic mocks."""
    candidate = getattr(value, name, default)
    return candidate if isinstance(candidate, (str, int, float, bool)) or candidate is None else default


def _has_provider_failure(source_status: Any, verification: Any) -> bool:
    """Return whether an attempted provider operation failed technically.

    Empty/no-match results remain non-failures. Provider errors are audited
    separately from the scientific abstention and can coexist with it.
    """
    normalized_status = _plain(source_status)
    if isinstance(normalized_status, dict) and any(
        str(value).upper() in {"ERROR", "TIMEOUT", "FAILED"}
        for value in normalized_status.values()
    ):
        return True

    def has_error_map(value: Any) -> bool:
        normalized = _plain(value)
        if isinstance(normalized, dict):
            for key, item in normalized.items():
                if key == "provider_errors" and isinstance(item, dict) and item:
                    return True
                if has_error_map(item):
                    return True
        elif isinstance(normalized, list):
            return any(has_error_map(item) for item in normalized)
        return False

    return has_error_map(verification)


@dataclass(frozen=True)
class ResearchRun:
    request_id: str
    question: str
    status: str
    answer: str
    retrieval_assessment: dict[str, Any]
    evidence: list[dict[str, Any]]
    interpretation: Any
    verification: Any
    judgment: Any
    stage_errors: dict[str, str]
    audit_path: str | None
    stage_error_details: dict[str, Any] = field(default_factory=dict)
    stage_timings_ms: dict[str, int] = field(default_factory=dict)
    workflow: str = "B"
    compound_name: str = ""
    compound_cid: int | None = None
    compound_smiles: str | None = None
    compound_formula: str | None = None
    compound_mw: float | None = None
    compound_inchikey: str | None = None
    compounds: list[str] = field(default_factory=list)
    structure_png_b64: str | None = None
    source_records: list[dict[str, Any]] = field(default_factory=list)
    source_status: dict[str, str] = field(default_factory=dict)
    provider_timings: list[dict[str, Any]] = field(default_factory=list)
    evidence_validation_score: int | None = None
    answer_relevance_score: int | None = None
    claim_verdicts: list[dict[str, Any]] = field(default_factory=list)
    router_result: dict[str, Any] | None = None
    intent_type: str | None = None
    evidence_package: dict[str, Any] | None = None
    graph_data: dict[str, Any] | None = None
    toxicity_contexts: list[dict[str, Any]] = field(default_factory=list)
    execution_path: list[dict[str, Any]] = field(default_factory=list)
    relevance_score: Any = None
    decision_score: Any = None
    score_breakdown: dict[str, Any] | None = None
    scientific_verdict: str | None = None
    administrative_decision: str | None = None
    relevance_score_status: str | None = None
    decision_score_status: str | None = None
    rs_components: list[dict[str, Any]] = field(default_factory=list)
    scientific_audit: list[dict[str, Any]] = field(default_factory=list)
    verification_coverage: dict[str, Any] = field(default_factory=dict)
    evidence_gaps: list[str] = field(default_factory=list)
    experiment_config: dict[str, Any] = field(default_factory=dict)
    final_execution_status: str | None = None
    actual_answer_approved: bool = False
    abstained: bool = False
    technical_execution_failure: bool = False
    execution_diagnostics: dict[str, Any] = field(default_factory=dict)


# Compound properties a Workflow A question can ask for, mapped to the PubChem record field that answers
# it. Ordered so the reply reads naturally when several are requested at once.
_PROPERTY_FIELDS: tuple[tuple[str, str, str], ...] = (
    (r"\b(?:molecular|chemical)\s+formula\b|\bformula\b", "molecular formula", "molecular_formula"),
    (r"\bmolecular\s+weight\b|\bmolar\s+mass\b|\bmol\.?\s*wt\.?\b|\bmw\b", "molecular weight", "molecular_weight"),
    (r"\b(?:canonical\s+)?smiles\b", "SMILES", "canonical_smiles"),
    (r"\binchikey\b", "InChIKey", "inchikey"),
    (r"\biupac(?:\s+name)?\b", "IUPAC name", "iupac_name"),
    (r"\b(?:pubchem\s+)?cid\b", "PubChem CID", "cid"),
)


def _requested_properties(question: str) -> list[tuple[str, str]]:
    """The compound properties this question explicitly asks for, as (label, record field).

    Returns an empty list when the question names none, so the caller falls back to the full summary.
    """
    return [(label, field) for pattern, label, field in _PROPERTY_FIELDS
            if re.search(pattern, question or "", re.I)]


def _format_workflow_a_answer(compound_name: str, compound_data: dict[str, Any], dailymed_data: dict[str, Any],
                              question: str = "") -> str:
    """Format a concise, source-grounded Research Assistant summary without Ollama."""
    lines: list[str] = []
    requested = _requested_properties(question)
    if requested:
        available = [(label, value) for label, key in requested
                     if (value := compound_data.get(key)) not in (None, "")]
        if compound_data.get("found") and available:
            body = " · ".join(f"{label} **{value}{' g/mol' if label == 'molecular weight' else ''}**"
                              for label, value in available)
            missing = [label for label, key in requested if not compound_data.get(key)]
            note = f" The requested {', '.join(missing)} was unavailable in this run." if missing else ""
            return (f"**{compound_name.title()}** · {body} "
                    f"(PubChem CID {compound_data.get('cid')}).{note}")
        return (f"The requested {', '.join(label for label, _ in requested)} was unavailable in this run. "
                "Check the PubChem retrieval status.")
    if compound_data.get("found"):
        lines.append(
            f"**{compound_name.title()}** (PubChem CID {compound_data.get('cid')}): "
            f"Formula `{compound_data.get('molecular_formula') or 'N/A'}`, "
            f"Molecular Weight `{compound_data.get('molecular_weight') or 'N/A'} g/mol`, "
            f"SMILES `{compound_data.get('canonical_smiles') or 'N/A'}`."
        )
        if compound_data.get("iupac_name"):
            lines.append(f"IUPAC Name: {compound_data['iupac_name']}.")
        pharm = compound_data.get("pharmacology_notes") or []
        if pharm:
            complete = [sentence for note in pharm for sentence in re.split(r"(?<=\.)\s+", str(note))
                        if sentence.endswith(".") and not sentence.endswith("...") and len(sentence) <= 450]
            if complete:
                lines.append("PubChem pharmacology excerpt — " + complete[0])
        if question and not re.search(r"\b(?:label|dailyMed|indications?|warnings?|ingredients?|safety|dosage)\b", question, re.I):
            return "\n\n".join(lines)
    else:
        pubchem_status = str(compound_data.get("status") or "UNAVAILABLE").upper()
        if pubchem_status == "NOT_FOUND":
            lines.append(f"No PubChem compound record was found for '{compound_name or 'the requested query'}'.")
        else:
            lines.append(
                f"PubChem lookup did not complete successfully ({pubchem_status}) for "
                f"'{compound_name or 'the requested query'}'; no absence conclusion can be drawn."
            )

    dm_status = dailymed_data.get("label_status", "UNAVAILABLE")
    if dm_status == "AVAILABLE":
        sections = dailymed_data.get("sections") or {}
        lines.append(f"DailyMed Product Label (setid: {dailymed_data.get('setid')}): {dailymed_data.get('title')}.")
        if sections.get("INDICATIONS AND USAGE"):
            lines.append(f"Indications: {sections['INDICATIONS AND USAGE'][:400]}")
        if sections.get("WARNINGS"):
            lines.append(f"Warnings: {sections['WARNINGS'][:400]}")
    else:
        lines.append(f"DailyMed Product Label: {dm_status} — {dailymed_data.get('message', 'No FDA SPL label found.')}")
    return "\n\n".join(lines)


class ResearchOrchestrator:
    def __init__(self, retriever: KnowledgeAgent | None = None,
                 interpreter: ChemistryPharmacologyAgent | None = None,
                 verifier: LiteratureVerificationAgent | None = None,
                 judge: JudgeAgent | None = None,
                 *, audit_dir: Path | str | None = None, top_k: int = 8,
                 llm_runtime: ChemLLMRuntime | None = None,
                 enable_agent3: bool = True, enable_agent4: bool = True,
                 enable_counter_evidence: bool = True,
                 enable_kg_fallback: bool = True,
                 random_seed: int | None = None) -> None:
        # One shared, serialized ChemLLM runtime: Agent 1 (retrieval tools) and Agent 2
        # (interpretation, no tools) use the same model through independent sessions.
        self.llm = llm_runtime or ChemLLMRuntime(SerializedOllamaClient())
        self.retriever = retriever or KnowledgeAgent(
            top_k=top_k, enable_kg_fallback=enable_kg_fallback,
            research_agent=ToolUsingResearchAgent(self.llm, enable_kg=enable_kg_fallback, top_k=top_k),
        )
        if retriever is not None and hasattr(self.retriever, "enable_kg_fallback"):
            self.retriever.enable_kg_fallback = bool(enable_kg_fallback)
        research_agent = getattr(self.retriever, "research_agent", None)
        if not isinstance(research_agent, ToolUsingResearchAgent):
            research_agent = None
        else:
            research_agent.enable_kg = bool(enable_kg_fallback)
        # Bounded generation: ChemLLM-7B can fall into a repetition loop on structured output; an unbounded
        # request then runs until the HTTP read timeout and the whole stage fails. A cap turns that into a
        # detectable truncation that Agent 2's repair attempt and validation already handle.
        agent2_cap = int(os.getenv("COSIN_AGENT2_MAX_TOKENS", "2048") or 2048)
        agent2_repair_cap = int(os.getenv("COSIN_AGENT2_RECOVERY_MAX_TOKENS", "1024") or 1024)
        self.interpreter = interpreter or ChemistryPharmacologyAgent(
            client=self.llm.client, model=self.llm.model, max_tokens=agent2_cap, recovery_max_tokens=agent2_repair_cap,
        )
        self.verifier = verifier or LiteratureVerificationAgent(counter_evidence_enabled=enable_counter_evidence)
        if verifier is not None and hasattr(self.verifier, "counter_evidence_enabled"):
            self.verifier.counter_evidence_enabled = bool(enable_counter_evidence)
        self.judge = judge or JudgeAgent()
        self.enable_agent3 = bool(enable_agent3)
        self.enable_agent4 = bool(enable_agent4)
        if random_seed is not None and (not isinstance(random_seed, int) or isinstance(random_seed, bool)):
            raise ValueError("random_seed must be an integer or None")
        self.random_seed = random_seed
        if random_seed is not None:
            for component in (self.llm, self.interpreter, self.judge):
                client = getattr(component, "client", None)
                if client is not None and hasattr(client, "seed"):
                    client.seed = random_seed
        agent1_budgets = getattr(research_agent, "budgets", None)
        self.experiment_config = {
            "random_seed": self.random_seed,
            "agent0_llm_planning": False,
            "agent0_deterministic": True,
            "agent1_chemllm_tool_loop": research_agent is not None,
            "agent1_kg_fallback": bool(getattr(self.retriever, "enable_kg_fallback", enable_kg_fallback)),
            "agent3_independent_verification": self.enable_agent3,
            "agent3_counter_evidence": bool(getattr(self.verifier, "counter_evidence_enabled", enable_counter_evidence)),
            "agent4_scientific_judge": self.enable_agent4,
            "models": {
                "agent0": {
                    "configured_model": None,
                    "deterministic": True,
                    "router_version": ROUTER_VERSION,
                },
                "agent1": {
                    "configured_model": _config_value(self.llm, "model", ""),
                    "prompt_template_version": AGENT1_PROMPT_VERSION,
                    "tool_registry_version": TOOL_REGISTRY_VERSION,
                    "shared_model_with_agent2": True,
                    "serialized_inference": bool(getattr(self.llm.client, "serialize", False)),
                    "budgets": ({k: getattr(agent1_budgets, k) for k in agent1_budgets.__dataclass_fields__}
                                if agent1_budgets is not None else None),
                },
                "agent2": {
                    "configured_model": _config_value(self.interpreter, "model", ""),
                    "prompt_template_version": AGENT2_PROMPT_VERSION,
                    "temperature": 0.0,
                    "num_ctx": _config_value(self.interpreter, "num_ctx"),
                    "max_tokens": _config_value(self.interpreter, "max_tokens"),
                    "recovery_max_tokens": _config_value(self.interpreter, "recovery_max_tokens"),
                },
                "agent4": {
                    "configured_model": _config_value(self.judge, "model", ""),
                    "prompt_template_version": JUDGE_PROMPT_VERSION,
                    "score_method": _config_value(self.judge, "method_version", RS_METHOD_VERSION),
                    "temperature": 0.0,
                    "num_ctx": _config_value(getattr(self.judge, "client", None), "num_ctx"),
                    "max_tokens": _config_value(self.judge, "max_tokens"),
                },
            },
        }
        self.audit_dir = Path(audit_dir) if audit_dir else PROJECT_ROOT / "data" / "processed" / "runs"
        self.top_k = top_k

    def run(self, question: str, on_progress: Any = None) -> ResearchRun:
        request_id = uuid.uuid4().hex
        run_started = time.perf_counter()
        timings: dict[str, int] = {}

        def finish(run: ResearchRun) -> ResearchRun:
            timings["total"] = round((time.perf_counter() - run_started) * 1000)
            final_status = run.final_execution_status or run.status
            answer_approved = bool(
                final_status in {"APPROVED", "APPROVED_WITH_LIMITATIONS"}
                and run.answer.strip() and not run.stage_errors
            )
            provider_technical_failure = _has_provider_failure(run.source_status, run.verification)
            package = run.evidence_package if isinstance(run.evidence_package, Mapping) else {}
            agent1 = package.get("agent1_model") if isinstance(package.get("agent1_model"), Mapping) else {}
            agent2_raw = getattr(run.interpretation, "raw_response", None)
            agent2_diag = agent2_raw.get("agent2_generation_diagnostics", {}) if isinstance(agent2_raw, Mapping) else {}
            agent2_attempts = list(agent2_diag.get("attempts", [])) if isinstance(agent2_diag, Mapping) else []
            agent4_raw = getattr(run.judgment, "raw_response", None)
            agent4_invalid = bool(
                getattr(run.judgment, "reasons", None)
                and any("invalid" in str(reason).casefold() or "remained invalid" in str(reason).casefold()
                        for reason in getattr(run.judgment, "reasons", []))
            )
            structured_failure = bool(
            agent1.get("invalid_model_actions")
            or agent1.get("schema_validation_failures")
                or any(str(item.get("validation", "")).upper() in {"INVALID_JSON", "TRUNCATED", "PARTIAL_INVALID", "CONTRACT_INVALID"}
                       for item in agent2_attempts if isinstance(item, Mapping))
                or bool(agent2_diag.get("failure_reason"))
                or agent4_invalid
            )
            model_inference_failure = bool(
            agent1.get("model_failures")
                or any(str(item.get("error") or item.get("status") or "").upper() in {"ERROR", "FAILED", "INFERENCE_FAILED"}
                       for item in agent2_attempts if isinstance(item, Mapping))
                or any(key in run.stage_errors for key in ("agent1", "agent2", "agent4"))
            )
            judge_truncated = (isinstance(agent4_raw, Mapping)
                               and agent4_raw.get("done_reason") in {"length", "max_tokens"})
            retrieval_truncated = any(
                item.get("done_reason") in {"length", "max_tokens"}
                for item in agent1.get("model_call_metrics") or [] if isinstance(item, Mapping)
            )
            output_truncated = judge_truncated or retrieval_truncated or bool(any(
                str(item.get("validation", "")).upper() == "TRUNCATED"
                or str(item.get("done_reason", "")).casefold() in {"length", "max_tokens"}
                for item in agent2_attempts if isinstance(item, Mapping)
            ))
            deterministic_fallback = bool(
                (run.judgment is not None and getattr(run.judgment, "model", None) is None)
                or agent1.get("fallback_used")
                or agent2_diag.get("fallback_used")
            )
            scientific_insufficiency = str(run.scientific_verdict or "").upper() in {
                "INSUFFICIENT_EVIDENCE", "NOT_EVALUABLE", "VERIFICATION_UNAVAILABLE",
            }
            execution_diagnostics = {
                "pipeline_completed": not bool(run.stage_errors),
                "provider_failure": provider_technical_failure,
                "model_inference_failure": model_inference_failure,
                "structured_output_failure": structured_failure,
                "output_truncated": output_truncated,
                "retrieval_output_truncated": retrieval_truncated,
                "judge_output_truncated": judge_truncated,
                "deterministic_fallback_used": deterministic_fallback,
                "degraded_execution": bool(structured_failure or model_inference_failure or deterministic_fallback or provider_technical_failure),
                "scientific_insufficiency": scientific_insufficiency,
                "answer_approved": answer_approved,
            }
            technical_failure = bool(run.stage_errors) or provider_technical_failure or model_inference_failure or structured_failure or output_truncated
            return self._audit(replace(
                run,
                stage_timings_ms=dict(timings),
                experiment_config=dict(self.experiment_config),
                final_execution_status=final_status,
                actual_answer_approved=answer_approved,
                abstained=final_status in {"ABSTAIN", "PARTIAL", "NEEDS_MORE_EVIDENCE"},
                technical_execution_failure=technical_failure,
                execution_diagnostics=execution_diagnostics,
            ))

        def notify(stage: str, status: str, details: Any = None) -> None:
            if callable(on_progress):
                try:
                    on_progress(stage, status, details)
                except Exception:
                    pass

        if not isinstance(question, str) or not question.strip():
            notify("intake", "failed", {"error": "question is empty"})
            return finish(ResearchRun(
                request_id, str(question or ""), "ABSTAIN", "", {"status": "INVALID_QUESTION"},
                [], None, None, None, {"intake": "question is empty"}, None,
            ))

        # Stage 0 — Rule-based Intent Detection & Routing (no Ollama)
        s0_start = time.perf_counter()
        notify("agent0", "running", {"stage_name": "Intent Detection & Routing"})
        route_start = time.perf_counter()
        router_res = route_query(question)
        timings["agent0_router"] = round((time.perf_counter() - route_start) * 1000)
        timings["agent0"] = round((time.perf_counter() - s0_start) * 1000)
        router_dict = asdict(router_res)
        if router_res.workflow not in {"A", "B"}:
            notify("agent0", "failed", {"error": "invalid workflow route"})
            return finish(ResearchRun(
                request_id, question, "ABSTAIN", "", {"status": "ROUTING_FAILED"},
                [], None, None, None, {"agent0": "invalid workflow route"}, None,
                router_result=router_dict, execution_path=[{"stage": "agent0", "status": "failed"}],
            ))
        notify("agent0", "completed", {
            "router_result": router_dict,
            "workflow": router_res.workflow,
            "compound_name": router_res.compound_name,
            "intent_type": router_res.intent_type,
            "is_ambiguous": router_res.is_ambiguous,
            "research_query": router_dict.get("research_query"),
            "timing_ms": timings["agent0"],
            "router_timing_ms": timings["agent0_router"],
        })

        errors: dict[str, str] = {}
        error_details: dict[str, Any] = {}
        workflow_mode = "factual" if router_res.workflow == WORKFLOW_A else "investigation"
        execution_path: list[dict[str, Any]] = [
            {"stage": "agent0", "status": "completed", "workflow": router_res.workflow},
            {"stage": "routing", "status": "validated", "selected_mode": workflow_mode},
        ]
        stage_started = time.perf_counter()
        notify("agent1", "running", {"stage_name": "Multi-Source Scientific Retrieval"})

        compound_data: dict[str, Any] = {}
        dailymed_data: dict[str, Any] = {}
        source_records_plain: list[dict[str, Any]] = []
        source_status: dict[str, str] = {}
        provider_timings: list[dict[str, Any]] = []
        evidence_package_obj: Any = None
        evidence_package_plain: dict[str, Any] | None = None
        graph_data_plain: dict[str, Any] | None = None
        toxicity_plain: list[dict[str, Any]] = []

        try:
            if isinstance(self.retriever, KnowledgeAgent):
                retrieval_method = (
                    self.retriever.retrieve_factual
                    if router_res.workflow == WORKFLOW_A
                    else self.retriever.retrieve_hypothesis
                )
                retrieval_res = retrieval_method(
                    question,
                    compound_name=router_res.compound_name,
                    intent_type=router_res.intent_type,
                    router_result=router_res,
                    top_k=self.top_k,
                    run_id=request_id,
                )
                compound_data = dict(retrieval_res.compound_data or {})
                dailymed_data = dict(retrieval_res.dailymed_data or {})
                source_status = dict(retrieval_res.source_status or {})
                provider_timings = list(getattr(retrieval_res, "provider_timings", []) or [])
                source_records_plain = [_plain(r) for r in retrieval_res.source_records]
                evidence_package_obj = retrieval_res.evidence_package
                evidence_package_plain = _plain(evidence_package_obj) if evidence_package_obj is not None else None
                graph_data_plain = dict(retrieval_res.graph_data or {}) if retrieval_res.graph_data else None
                if evidence_package_obj is not None:
                    toxicity_plain = [_plain(t) for t in getattr(evidence_package_obj, "toxicity_contexts", [])]
                evidence = [
                    {
                        "evidence_id": rec.record_id,
                        "chunk_id": rec.record_id,
                        "rank": idx,
                        "source": rec.title or rec.provider,
                        "source_title": rec.title or rec.provider,
                        "source_id": rec.record_id,
                        "provider": rec.provider,
                        "source_url": rec.source_url,
                        "section": rec.metadata.get("section", rec.provider.upper()),
                        "page": None,
                        "text": rec.content,
                        "content": rec.content,
                        "compound_name": rec.compound_name,
                        "pmid": rec.pmid,
                        "doi": rec.doi,
                        "metadata": dict(rec.metadata),
                        "run_id": request_id,
                        "pmc_id": rec.pmc_id,
                        "pubchem_cid": rec.pubchem_cid,
                        "spl_setid": rec.spl_setid,
                        "retrieved_at": rec.retrieved_at,
                        "content_hash": rec.content_hash,
                        "relevance_score": rec.relevance_score,
                        "evidence_tier": getattr(rec, "evidence_tier", "individual_compound"),
                        "evidence_directness": getattr(rec, "evidence_directness", "unknown"),
                        "relevance_category": getattr(rec, "relevance_category", "INDIRECT_MECHANISTIC_EVIDENCE"),
                        "stance": getattr(rec, "stance", "neutral"),
                        "experimental_model": getattr(rec, "experimental_model", ""),
                        "study_type": getattr(rec, "study_type", ""),
                        "species": getattr(rec, "species", ""),
                        "abstract_available": rec.metadata.get("abstract_available"),
                    }
                    for idx, rec in enumerate(retrieval_res.source_records, start=1)
                ]
                assessment = self.retriever.assess_evidence(question, evidence)
            else:
                # Legacy retrieval adapters remain supported, but routing is already
                # validated and selected before this workflow-specific call.
                evidence = self.retriever.search(question, top_k=self.top_k)
                assessment = self.retriever.assess_evidence(question, evidence)
                if router_res.workflow != WORKFLOW_A:
                    # Adapt legacy retrieval plugins into the same validated,
                    # current-run package contract used by the first-party Agent 1.
                    normalized: list[SourceRecord] = []
                    for idx, item in enumerate(evidence, start=1):
                        data = item if isinstance(item, dict) else _plain(item)
                        evidence_id = str(data.get("evidence_id") or data.get("source_id") or f"{request_id}:agent1:{idx}")
                        data["evidence_id"] = evidence_id
                        data.setdefault("source_id", evidence_id)
                        data.setdefault("run_id", request_id)
                        # Legacy retrieval plugins do not carry Agent 1's
                        # validated relevance labels. Keep their records
                        # unclassified so Agent 2 cannot treat them as direct
                        # or indirect evidence by default.
                        data.setdefault("relevance_category", "UNCLASSIFIED")
                        record = SourceRecord(
                            record_id=evidence_id,
                            provider=str(data.get("provider") or "legacy_retriever"),
                            source_url=str(data.get("source_url") or ""),
                            title=str(data.get("title") or data.get("source_title") or data.get("source") or "Retrieved evidence"),
                            content=str(data.get("content") or data.get("text") or ""),
                            compound_name=str(data.get("compound_name") or router_res.compound_name or ""),
                            run_id=request_id,
                            pmid=str(data["pmid"]) if data.get("pmid") else None,
                            pmc_id=str(data["pmc_id"]) if data.get("pmc_id") else None,
                            relevance_score=float(data.get("relevance_score") or 0),
                            evidence_tier=str(data.get("evidence_tier") or "direct_hypothesis"),
                            evidence_directness=str(data.get("evidence_directness") or "unknown"),
                            relevance_category=str(data.get("relevance_category") or "UNCLASSIFIED"),
                            stance=str(data.get("stance") or "neutral"),
                            experimental_model=str(data.get("experimental_model") or ""),
                        )
                        normalized.append(record)
                    evidence_package_obj = EvidencePackage(
                        original_hypothesis=question,
                        router_extraction=router_dict,
                        compounds={},
                        direct_studies=normalized,
                        coverage=EvidenceCoverage(
                            direct_evidence_found=bool(normalized),
                            sufficiency_status="PARTIAL" if normalized else "INSUFFICIENT",
                        ),
                        run_id=request_id,
                    )
                    evidence_package_plain = _plain(evidence_package_obj)
        except Exception as exc:
            timings["agent1"] = round((time.perf_counter() - stage_started) * 1000)
            error_details["agent1"] = str(exc)[:500]
            notify("agent1", "failed", {"error": type(exc).__name__})
            return finish(ResearchRun(
                request_id, question, "ABSTAIN", "", {"status": "RETRIEVAL_FAILED"}, [],
                exc, None, None, {"agent1": type(exc).__name__}, None,
                stage_error_details=error_details,
                workflow=router_res.workflow,
                compound_name=router_res.compound_name,
                router_result=router_dict,
                intent_type=router_res.intent_type,
            ))

        timings["agent1"] = round((time.perf_counter() - stage_started) * 1000)
        if (isinstance(evidence_package_obj, EvidencePackage) and evidence_package_obj.frozen_digest
                and not verify_frozen(evidence_package_obj)):
            error_details["agent1"] = "EvidencePackage failed its integrity check before Agent 2."
            notify("agent1", "failed", {"error": "EvidencePackageIntegrityError"})
            return finish(ResearchRun(
                request_id, question, "ABSTAIN", "", {"status": "RETRIEVAL_FAILED"}, [],
                None, None, None, {"agent1": "EvidencePackageIntegrityError"}, None,
                stage_error_details=error_details, workflow=router_res.workflow,
                compound_name=router_res.compound_name, router_result=router_dict, intent_type=router_res.intent_type,
            ))
        a1_status = "completed" if assessment.get("status") == "RETRIEVAL_RELEVANT_REVIEW_REQUIRED" else "needs_attention"
        execution_path.append({"stage": "agent1", "status": a1_status, "mode": workflow_mode})
        notify("agent1", a1_status, {
            "evidence": evidence,
            "assessment": assessment,
            "candidates_count": len(evidence),
            "source_status": source_status,
            "provider_timings": provider_timings,
            "timing_ms": timings["agent1"],
        })

        common_kwargs: dict[str, Any] = {
            "workflow": router_res.workflow,
            "compound_name": router_res.compound_name or str(compound_data.get("compound_name", "")),
            "compound_cid": compound_data.get("cid"),
            "compound_smiles": compound_data.get("canonical_smiles"),
            "compound_formula": compound_data.get("molecular_formula"),
            "compound_mw": compound_data.get("molecular_weight"),
            "compound_inchikey": compound_data.get("inchikey"),
            "compounds": list(router_res.compounds or ([router_res.compound_name] if router_res.compound_name else [])),
            "structure_png_b64": compound_data.get("structure_png_b64"),
            "source_records": source_records_plain,
            "source_status": source_status,
            "provider_timings": provider_timings,
            "stage_error_details": error_details,
            "router_result": router_dict,
            "intent_type": router_res.intent_type,
            "evidence_package": evidence_package_plain,
            "graph_data": graph_data_plain,
            "toxicity_contexts": toxicity_plain,
            "execution_path": execution_path,
        }

        # Workflow A — Fast Research Assistant Path (No Ollama, skips Agents 2-4)
        if router_res.workflow == WORKFLOW_A:
            for stage in ("agent2", "agent3", "agent4"):
                notify(stage, "skipped", {"message": "Workflow A does not invoke scientific hypothesis agents."})
                execution_path.append({"stage": stage, "status": "skipped", "reason": "workflow_a"})
            if router_res.intent_type in FOCUSED_LOOKUPS:
                answer_a, found = format_lookup(router_res.research_query, evidence)
                status_a = "COMPLETED" if found else "NEEDS_MORE_EVIDENCE"
            else:
                answer_a = _format_workflow_a_answer(
                    common_kwargs["compound_name"], compound_data, dailymed_data, question
                )
                status_a = "COMPLETED" if (compound_data.get("found") or evidence) else "NEEDS_MORE_EVIDENCE"
            if re.search(r"\b(?:molecular|chemical) formula\b", question, re.I) and not (
                compound_data.get("found") and compound_data.get("molecular_formula")
            ):
                status_a = "NEEDS_MORE_EVIDENCE"
            return finish(ResearchRun(
                request_id, question, status_a, answer_a, assessment, evidence,
                None, None, None, errors, None, **common_kwargs,
            ))

        # Workflow B — Full Research Investigation
        assessment_status = str(assessment.get("status", "")).upper()
        interpretation = None
        # Agent 2 returns a local evidence-gap report without calling Ollama
        # when the validated evidence set is empty. This preserves the stage's
        # report contract while keeping unclassified/irrelevant records out.
        agent2_allowed = assessment_status not in {"RETRIEVAL_FAILED"}
        if agent2_allowed:
            stage_started = time.perf_counter()
            notify("agent2", "running", {
                "stage_name": "Chemistry & Pharmacology Analysis",
                "model": getattr(self.interpreter, "model", "ChemLLM-7B"),
            })
            try:
                interpretation = self.interpreter.interpret(
                    question,
                    evidence,
                    compound_name=common_kwargs["compound_name"],
                    compound_names=common_kwargs["compounds"],
                    compound_smiles=common_kwargs["compound_smiles"],
                    # Agent 2 gets an independent deep copy with Agent 1's plan and tool history removed.
                    evidence_package=(package_for_interpretation(evidence_package_obj)
                                      if isinstance(evidence_package_obj, EvidencePackage) else evidence_package_obj),
                    run_id=request_id,
                )
                retrieval_sufficient = bool(evidence) and assessment_status not in {
                    "INSUFFICIENT", "INSUFFICIENT_EVIDENCE", "RETRIEVAL_INSUFFICIENT_EVIDENCE",
                }
                if not retrieval_sufficient:
                    # Keep Agent 2's evidence-gap output contract, but do not
                    # allow a downstream/model adapter to invent claims when
                    # Agent 1 supplied no validated evidence for this run.
                    gap_text = (
                        "No validated relevant study evidence was available for this run. "
                        "The system searched independently, but cannot report findings or assess the hypothesis."
                    )
                    gap_summary = {
                        "original_hypothesis": question,
                        "entities_involved": list(router_res.compounds or ([router_res.compound_name] if router_res.compound_name else [])),
                        "summary_text": gap_text,
                        "evidence_status": "INSUFFICIENT_EVIDENCE",
                        "studies_discovered": [],
                        "available_records_count": 0,
                        "evidence_basis": [],
                        "limitations_and_unresolved": [
                            "Agent 1 did not provide relevant evidence that passed retrieval sufficiency checks."
                        ],
                    }
                    interpretation = InterpretationResult(
                        status="INSUFFICIENT_EVIDENCE",
                        model=str(getattr(interpretation, "model", getattr(self.interpreter, "model", "ChemLLM"))),
                        answer=gap_text,
                        claims=[],
                        warnings=list(getattr(interpretation, "warnings", []) or []) + [
                            "Evidence-gap report: Agent 1 did not provide validated relevant evidence; claims were suppressed."
                        ],
                        raw_response=getattr(interpretation, "raw_response", None),
                        raw_content=getattr(interpretation, "raw_content", None),
                        structured_summary=gap_summary,
                        run_id=request_id,
                    )
                timings["agent2"] = round((time.perf_counter() - stage_started) * 1000)
                a2_status = "completed" if getattr(interpretation, "status", "") == "COMPLETED" else "needs_attention"
                execution_path.append({"stage": "agent2", "status": a2_status})
                notify("agent2", a2_status, {
                    "interpretation": interpretation,
                    "claims": getattr(interpretation, "claims", []),
                    "timing_ms": timings["agent2"],
                })
            except Exception as exc:
                timings["agent2"] = round((time.perf_counter() - stage_started) * 1000)
                errors["agent2"] = type(exc).__name__
                agent2_detail: dict[str, Any] = {"message": str(exc)[:500]}
                raw_response = getattr(exc, "raw_response", None)
                raw_content = getattr(exc, "raw_content", None)
                if raw_response is not None:
                    agent2_detail["raw_response"] = _plain(raw_response)
                if raw_content is not None:
                    agent2_detail["raw_content"] = raw_content
                error_details["agent2"] = agent2_detail
                interpretation = exc
                execution_path.append({"stage": "agent2", "status": "failed", "error": type(exc).__name__})
                notify("agent2", "failed", {"error": type(exc).__name__, "message": str(exc)[:500]})
        else:
            reason = "No current-run evidence was available." if not evidence else "Agent 1 assessed current-run evidence as insufficient."
            execution_path.append({"stage": "agent2", "status": "skipped", "reason": reason})
            notify("agent2", "skipped", {"message": reason})
        interpretation_completed = getattr(interpretation, "status", "") == "COMPLETED"
        agent2_claims = list(getattr(interpretation, "claims", []) or []) if interpretation_completed else []
        agent2_summary = (
            getattr(interpretation, "structured_summary", {})
            if interpretation_completed and isinstance(getattr(interpretation, "structured_summary", {}), dict)
            else None
        )

        if (isinstance(evidence_package_obj, EvidencePackage) and evidence_package_obj.frozen_digest
                and not verify_frozen(evidence_package_obj)):
            errors["evidence_package"] = "EvidencePackageMutatedDuringAgent2"
            error_details["evidence_package"] = "Frozen EvidencePackage changed while Agent 2 ran."
        stage_started = time.perf_counter()
        notify("agent3", "running", {
            "stage_name": "Scientific Literature Verification",
            "providers": ["NCBI PubMed", "Europe PMC"],
        })
        try:
            synonyms = list(compound_data.get("synonyms") or [])
            if evidence_package_obj is None:
                raise ValueError("Workflow B requires an Agent 1 EvidencePackage")
            if self.enable_agent3:
                agent3_input = Agent3Input(
                    run_id=request_id,
                    original_hypothesis=question,
                    evidence_package=evidence_package_obj,
                    agent2_summary=agent2_summary,
                    agent2_claims=agent2_claims,
                    agent2_failure=errors.get("agent2"),
                )
                verification = self.verifier.verify(
                    agent3_input,
                    compound_name=common_kwargs["compound_name"],
                    compound_aliases=synonyms,
                )
            else:
                skipped_claims = [
                    {"claim_id": str(_plain(claim).get("claim_id", "")),
                     "status": "SKIPPED_ABLATION", "run_id": request_id,
                     "records": [], "evidence_ids": []}
                    for claim in agent2_claims
                ]
                verification = {
                    "status": "SKIPPED_ABLATION",
                    "run_id": request_id,
                    "claims": skipped_claims,
                    "claim_searches": skipped_claims,
                    "claim_path_status": "SKIPPED_ABLATION",
                    "original_hypothesis_search": {
                        "path_type": "ORIGINAL_HYPOTHESIS", "status": "SKIPPED_ABLATION",
                        "run_id": request_id, "records": [], "evidence_ids": [],
                    },
                    "counter_evidence_searches": [],
                    "warnings": ["Agent 3 was disabled by the selected experiment configuration."],
                }
            verification_run_id = (verification.get("run_id", "") if isinstance(verification, dict)
                                   else getattr(verification, "run_id", ""))
            if verification_run_id and verification_run_id != request_id:
                raise ValueError("Agent 3 findings belong to a different research run")
            if isinstance(verification, dict):
                verification.setdefault("run_id", request_id)
            elif not verification_run_id:
                setattr(verification, "run_id", request_id)
        except Exception as exc:
            errors["agent3"] = type(exc).__name__
            error_details["agent3"] = str(exc)[:500]
            failed_claims = [
                {"claim_id": str(_plain(claim).get("claim_id", "")), "path_type": "CLAIM", "status": "UNAVAILABLE", "run_id": request_id, "records": [], "evidence_ids": [], "provider_errors": {"verifier": type(exc).__name__}}
                for claim in agent2_claims
            ]
            verification = {
                "status": "FAILED", "run_id": request_id, "claims": failed_claims,
                "claim_searches": failed_claims,
                "claim_path_status": "FAILED" if failed_claims else "SKIPPED_NO_VALID_CLAIMS",
                "agent2_failure": errors.get("agent2"),
                "original_hypothesis_search": {"path_type": "ORIGINAL_HYPOTHESIS", "status": "FAILED", "run_id": request_id, "records": [], "evidence_ids": []},
                "counter_evidence_searches": [
                    {"path_type": "COUNTER_EVIDENCE", "claim_id": claim_id, "status": "FAILED", "run_id": request_id, "records": [], "evidence_ids": []}
                    for claim_id in [None, *[item["claim_id"] for item in failed_claims]]
                ],
                "warnings": ["Verifier raised an error."],
            }
        timings["agent3"] = round((time.perf_counter() - stage_started) * 1000)
        v_status = verification.get("status", "") if isinstance(verification, dict) else getattr(verification, "status", "")
        a3_status = (
            "skipped" if not self.enable_agent3 else
            "completed" if v_status in {"COMPLETED", "CLAIM_VERIFICATION_COMPLETED"}
            else "failed" if v_status in {"UNAVAILABLE", "FAILED"}
            else "needs_attention"
        )
        execution_path.append({"stage": "agent3", "status": a3_status})
        notify("agent3", a3_status, {
            "verification": verification,
            "status": v_status,
            "timing_ms": timings["agent3"],
        })

        if (not self.enable_agent3 or not self.enable_agent4
                or not interpretation_completed or not agent2_claims):
            interpretation_summary = getattr(interpretation, "structured_summary", {}) or {}
            model_failure = interpretation_summary.get("model_output_failure") if isinstance(interpretation_summary, dict) else None
            if not self.enable_agent3:
                reason = "Agent 4 was skipped because Agent 3 independent verification was disabled by the selected experiment configuration."
            elif not self.enable_agent4:
                reason = "Agent 4 was disabled by the selected experiment configuration."
            elif model_failure:
                reason = (
                    "Agent 4 was skipped because Agent 2 could not produce a valid evidence-linked response "
                    f"after its bounded repair attempt: {model_failure}"
                )
            else:
                reason = (
                    "Agent 4 was skipped because Agent 2 returned no valid evidence-grounded claims; "
                    "independent Agent 3 hypothesis and counter-evidence searches were still recorded."
                )
            execution_path.append({"stage": "agent4", "status": "skipped", "reason": reason})
            notify("agent4", "skipped", {"message": reason})
            final_state = "PARTIAL" if errors.get("agent2") else "ABSTAIN"
            method_version = getattr(self.judge, "method_version", RS_METHOD_VERSION)
            if not isinstance(method_version, str) or not method_version:
                method_version = RS_METHOD_VERSION
            unavailable_score_breakdown = {
                "method": method_version,
                "relevance_score": {"value": None, "status": "NOT_EVALUABLE", "components": []},
                "decision_score": {"value": None, "status": "NOT_EVALUABLE", "counts": {}, "denominator": 0},
            }
            return finish(ResearchRun(
                request_id, question, final_state, "", assessment, evidence,
                interpretation, verification, None, errors, None,
                score_breakdown=unavailable_score_breakdown,
                scientific_verdict="NOT_EVALUABLE",
                administrative_decision="NOT_EVALUABLE",
                relevance_score_status="NOT_EVALUABLE",
                decision_score_status="NOT_EVALUABLE",
                evidence_gaps=[reason],
                **common_kwargs,
            ))

        stage_started = time.perf_counter()
        notify("agent4", "running", {
            "stage_name": "Scientific Quality Review",
            "model": getattr(self.judge, "model", "llama3.2:3b"),
        })
        try:
            evidence_registry: dict[str, dict[str, Any]] = {}
            for record in source_records_plain:
                data = dict(record)
                evidence_id = str(data.get("record_id") or data.get("evidence_id") or "")
                if evidence_id:
                    data["evidence_id"] = evidence_id
                    data.update(canonical_evidence_dict(data, retrieval_agent="agent1", run_id=request_id))
                    evidence_registry[evidence_id] = data
            search_paths: list[Any] = []
            for path_name in ("original_hypothesis_search", "claim_searches", "counter_evidence_searches"):
                value = verification.get(path_name) if isinstance(verification, dict) else getattr(verification, path_name, None)
                if isinstance(value, (list, tuple)):
                    search_paths.extend(value)
                elif value is not None:
                    search_paths.append(value)
            search_paths.extend(verification.get("claims", []) if isinstance(verification, dict) else getattr(verification, "claims", []))
            for path in search_paths:
                path_data = _plain(path)
                for record in path_data.get("records", []) if isinstance(path_data, dict) else []:
                    if not isinstance(record, dict):
                        continue
                    evidence_id = str(record.get("evidence_id") or record.get("record_id") or "")
                    if evidence_id:
                        record["evidence_id"] = evidence_id
                        record.update(canonical_evidence_dict(
                            record, retrieval_agent=str(record.get("retrieval_agent") or "agent3"),
                            run_id=request_id,
                        ))
                        existing = evidence_registry.get(evidence_id)
                        if existing is None:
                            evidence_registry[evidence_id] = record
                        else:
                            for field_name in ("claim_ids", "provenance", "provider_provenance"):
                                merged = list(existing.get(field_name, []) or []) + list(record.get(field_name, []) or [])
                                existing[field_name] = sorted(set(str(item) for item in merged))
                            path = str(record.get("retrieval_path") or "")
                            paths = list(existing.get("retrieval_paths", []) or [])
                            if path:
                                paths.append(path)
                            existing["retrieval_paths"] = sorted(set(paths))
            agent4_input = Agent4Input(
                run_id=request_id,
                original_hypothesis=question,
                evidence_package=evidence_package_obj,
                agent2_summary={
                    **(getattr(interpretation, "structured_summary", {})
                       if isinstance(getattr(interpretation, "structured_summary", {}), dict) else {}),
                    "material_claims": interpretation.claims,
                },
                agent2_claims=interpretation.claims,
                agent3_findings=verification,
                evidence_registry=list(evidence_registry.values()),
            )
            judgment = self.judge.evaluate(
                agent4_input, interpretation=interpretation,
                compound_name=common_kwargs["compound_name"],
                requested_endpoints=router_res.proposed_effects,
            )
        except Exception as exc:
            errors["agent4"] = type(exc).__name__
            error_details["agent4"] = str(exc)[:500]
            timings["agent4"] = round((time.perf_counter() - stage_started) * 1000)
            execution_path.append({"stage": "agent4", "status": "failed", "error": type(exc).__name__})
            notify("agent4", "failed", {"error": type(exc).__name__, "message": str(exc)[:500]})
            return finish(ResearchRun(
                request_id, question, "ABSTAIN", "", assessment, evidence,
                interpretation, verification, exc, errors, None, **common_kwargs,
            ))
        timings["agent4"] = round((time.perf_counter() - stage_started) * 1000)
        if (isinstance(evidence_package_obj, EvidencePackage) and evidence_package_obj.frozen_digest
                and not verify_frozen(evidence_package_obj) and "evidence_package" not in errors):
            errors["evidence_package"] = "EvidencePackageMutatedDuringReview"
            error_details["evidence_package"] = "Frozen EvidencePackage changed during Agents 2-4."
        final_status = judgment.status
        execution_path.append({"stage": "agent4", "status": "completed"})
        if errors or final_status not in {"APPROVED", "APPROVED_WITH_LIMITATIONS"}:
            if final_status in {"APPROVED", "APPROVED_WITH_LIMITATIONS"}:
                final_status = "NEEDS_MORE_EVIDENCE"

        claim_verdicts = [
            {
                "claim_id": c.claim_id,
                "decision": c.decision,
                "claim_verdict": getattr(c, "claim_verdict", "INSUFFICIENT_EVIDENCE"),
                "scientific_outcome": getattr(c, "scientific_outcome", getattr(c, "claim_verdict", "INSUFFICIENT_EVIDENCE")),
                "evidence_validation_score": getattr(c, "evidence_validation_score", 0),
                "answer_relevance_score": getattr(c, "answer_relevance_score", 0),
                "rationale": c.rationale,
                "evidence_ids": list(c.evidence_ids),
                "warnings": list(c.warnings),
                "evidence_relations": _plain(getattr(c, "evidence_relations", []) or []),
            }
            for c in getattr(judgment, "claims", [])
        ]

        notify("agent4", "completed", {
            "judgment": judgment,
            "final_status": final_status,
            "timing_ms": timings["agent4"],
        })
        result = ResearchRun(
            request_id, question, final_status,
            judgment.answer if final_status in {"APPROVED", "APPROVED_WITH_LIMITATIONS"} else "",
            assessment, evidence,
            interpretation, verification, judgment, errors, None,
            evidence_validation_score=getattr(judgment, "evidence_validation_score", None),
            answer_relevance_score=getattr(judgment, "answer_relevance_score", None),
            claim_verdicts=claim_verdicts,
            relevance_score=getattr(judgment, "relevance_score", None),
            decision_score=getattr(judgment, "decision_score", None),
            score_breakdown=getattr(judgment, "score_breakdown", None),
            scientific_verdict=getattr(judgment, "scientific_verdict", None),
            administrative_decision=getattr(judgment, "administrative_decision", None) or judgment.status,
            relevance_score_status=getattr(judgment, "relevance_score_status", None),
            decision_score_status=getattr(judgment, "decision_score_status", None),
            rs_components=[_plain(item) for item in (getattr(judgment, "rs_components", []) or [])],
            scientific_audit=[_plain(item) for item in (getattr(judgment, "scientific_audit", []) or [])],
            verification_coverage=_plain(getattr(judgment, "verification_coverage", {}) or {}),
            evidence_gaps=list(getattr(judgment, "evidence_gaps", []) or []),
            **common_kwargs,
        )
        return finish(result)

    def _audit(self, run: ResearchRun) -> ResearchRun:
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        path = self.audit_dir / f"{run.request_id}.json"
        payload = _plain(run)
        # Do not bloat audit JSON with huge base64 PNG strings if unneeded; keep flag/metadata
        if isinstance(payload.get("structure_png_b64"), str) and len(payload["structure_png_b64"]) > 64000:
            payload["structure_png_b64"] = None
        def strip_large_images(value: Any) -> None:
            if isinstance(value, dict):
                for key, item in list(value.items()):
                    if key == "structure_png_b64" and isinstance(item, str) and len(item) > 64000:
                        value[key] = None
                    else:
                        strip_large_images(item)
            elif isinstance(value, list):
                for item in value:
                    strip_large_images(item)
        strip_large_images(payload.get("evidence_package"))
        payload["created_at"] = datetime.now(timezone.utc).isoformat()
        payload["schema_version"] = "cosin.research-run.v1"
        payload["audit_path"] = str(path)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
        return replace(run, audit_path=str(path))
