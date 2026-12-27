"""COSIN Final Scientific Research Report Component (v3.0).

Supports:
- Workflow A (Research Assistant): Compound identity (with InChIKey & 2D structure),
  multi-compound comparison, toxicity context table, DailyMed status, and references.
- Workflow B (Research Investigation): 17-section Scientific Investigation Report
  with verbatim hypothesis, KG fallback paths, Agent 2 summary, Agent 3 verification,
  claim-level verdicts, and EVS/ARS with status distinction.
"""

from __future__ import annotations

import logging
import math
from html import escape
from collections.abc import Mapping
from typing import Any
import streamlit as st
from ui.structure_view import render_compound_card
from ui.theme import render_status_pill
from ui.source_display import plain_passage, references, source_link
from agents.retrieval.trial_focus import trial_focus

_LOGGER = logging.getLogger(__name__)


def _val(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _safe_mapping(value: Any, field: str) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "__dict__"):
        return vars(value)
    if value is None or value == "":
        return {}
    _LOGGER.warning("Malformed UI mapping field %s: type=%s", field, type(value).__name__)
    return {}


def _safe_items(value: Any, field: str) -> list[Any]:
    if isinstance(value, list):
        return list(value)
    if isinstance(value, (tuple, set)):
        return sorted(value, key=str) if isinstance(value, set) else list(value)
    if isinstance(value, str):
        return [value] if value else []
    if value is None:
        return []
    _LOGGER.warning("Malformed UI sequence field %s: type=%s", field, type(value).__name__)
    return []


def _safe_records(value: Any, field: str) -> list[Any]:
    records = _safe_items(value, field)
    valid = [item for item in records if isinstance(item, Mapping) or hasattr(item, "__dict__")]
    if len(valid) != len(records):
        _LOGGER.warning("Malformed UI record entries in %s: rejected=%s", field, len(records) - len(valid))
    return valid


def _safe_join(value: Any, field: str, *, empty: str = "N/A") -> str:
    if isinstance(value, str):
        return value.strip() or empty
    if isinstance(value, (list, tuple, set)):
        items = sorted(value, key=str) if isinstance(value, set) else list(value)
        if all(isinstance(item, str) for item in items):
            return ", ".join(item for item in items if item.strip()) or empty
    if value is None or value == [] or value == () or value == set():
        return empty
    _LOGGER.warning("Malformed UI text-list field %s: type=%s", field, type(value).__name__)
    return "Coverage details unavailable" if field == "compounds_covered" else empty


def _safe_coverage_compounds(coverage: Any) -> str:
    value = _val(coverage, "compounds_covered", None)
    if isinstance(value, (list, tuple, set)) and all(isinstance(item, str) for item in value):
        items = sorted(value, key=str) if isinstance(value, set) else list(value)
        return ", ".join(item for item in items if item.strip()) or "None"
    if isinstance(value, str):
        return value.strip() or "None"
    if isinstance(value, (list, tuple, set)) and not value:
        return "None"
    _LOGGER.warning("Malformed compounds_covered field in report: type=%s", type(value).__name__)
    return "Coverage details unavailable"


def _verdict_badge_html(verdict: str) -> str:
    colors = {
        "SUPPORTED": ("#1E6F50", "#E6F4EA"),
        "PARTIALLY_SUPPORTED": ("#7B5B00", "#FFF4CC"),
        "MIXED_EVIDENCE": ("#9C5700", "#FEF3C7"),
        "CONTRADICTED": ("#A61B1B", "#FDE8E8"),
        "NEUTRAL": ("#4A5568", "#EDF2F7"),
        "INSUFFICIENT_EVIDENCE": ("#4A5568", "#EDF2F7"),
        "NOT_EVALUABLE": ("#3B4A6B", "#EBF4FF"),
        "VERIFICATION_UNAVAILABLE": ("#4A5568", "#EDF2F7"),
    }
    fg, bg = colors.get(verdict, ("#4A5568", "#EDF2F7"))
    return (
        f'<span style="background-color:{bg};color:{fg};padding:0.15rem 0.5rem;'
        f'border-radius:4px;font-size:0.75rem;font-weight:600;">{verdict}</span>'
    )


def _render_toxicity_table(tox_list: list[dict[str, Any]]) -> None:
    tox_list = _safe_records(tox_list, "toxicity_contexts")
    if not tox_list:
        st.caption("No regulatory or toxicity context was retrieved.")
        return
    st.caption("Regulatory and hazard findings are shown as source context; they are not experimental comparisons.")
    rows = [
        {
            "Context": _val(t, "context_type", "REGULATORY_HAZARD"),
            "Compound": _val(t, "compound_name", ""),
            "Finding": _val(t, "finding", ""),
            "Source": _val(t, "source_id", ""),
        }
        for t in tox_list
    ]
    st.dataframe(rows, width="stretch", hide_index=True)


def _render_experimental_comparisons() -> None:
    """Report availability without turning hazard records into study comparisons."""
    st.caption("No validated study-specific experimental comparison available.")


def _classify_hypothesis_relevance(record: Any) -> str:
    """Classify one retrieved abstract against the aspirin-fluorination hypothesis.

    This report label is intentionally stricter than Agent 1's retrieval tier:
    a record is direct only when the retrieved content is tagged as exact direct
    evidence and the content itself names aspirin, a fluorine modification, and
    an anti-inflammatory/COX endpoint.
    """
    title = str(_val(record, "title", "") or _val(record, "source_title", ""))
    content = str(_val(record, "content", "") or _val(record, "text", ""))
    text = f"{title} {content}".casefold()
    tier = str(_val(record, "evidence_tier", "") or "").casefold()
    category = str(_val(record, "relevance_category", "") or "").upper()

    names_aspirin = "aspirin" in text or "acetylsalicylic acid" in text
    fluorine_mention = any(term in text for term in ("fluor", "trifluoromethyl", "organo-fluorine"))
    modified_aspirin = any(
        marker in text for marker in (
            "fluorinated aspirin", "fluorination of aspirin", "fluoro aspirin",
            "fluoroaspirin", "fluorine-modified aspirin", "fluorine modified aspirin",
            "fluorinated acetylsalicylic acid", "fluorination of acetylsalicylic acid",
        )
    )
    aspirin_modification_study = modified_aspirin and any(
        term in text for term in ("anti-inflammatory", "prostaglandin", "cyclooxygenase", "cox-")
    )
    if (
        tier == "direct_hypothesis"
        and category == "EXACT_DIRECT_EVIDENCE"
        and aspirin_modification_study
    ):
        return "Direct experimental evidence"

    study_objective = any(term in text for term in ("objective:", "aim of this study", "we investigated", "we examined"))
    fluorination_research = fluorine_mention and study_objective and any(
        term in text for term in ("synthesized", "synthesis", "effects", "production", "activity")
    )
    if fluorination_research:
        return "Related fluorination research"

    if names_aspirin and not fluorine_mention:
        return "Aspirin background"

    has_cox_research = any(term in text for term in ("cox-1", "cox-2", "cyclooxygenase"))
    has_experimental_context = bool(
        _val(record, "experimental_model", "")
        or _val(record, "study_type", "")
        or any(term in text for term in ("in vitro", "assay", "tested", "synthesis", "cell line"))
    )
    if has_cox_research and has_experimental_context:
        return "Other COX research"
    return "Irrelevant"


def _render_hypothesis_relevance(records: list[Any], direct_evidence_found: bool, *, question: str = "",
                                 historical_scope_gap: bool = False) -> None:
    """Show topical relevance separately from exact direct-evidence coverage."""
    distinct: list[Any] = []
    seen: set[str] = set()
    for record in records:
        record_id = str(_val(record, "record_id", "") or _val(record, "evidence_id", "") or "")
        key = record_id or f"{_val(record, 'title', '')}:{_val(record, 'source_title', '')}"
        if key in seen:
            continue
        seen.add(key)
        distinct.append(record)
    rows = []
    for record in distinct[:5]:
        title = str(_val(record, "title", "") or _val(record, "source_title", "") or "Source record")
        content = plain_passage(_val(record, "content", "") or _val(record, "text", ""))
        rows.append({
            "Source record": title,
            ("Saved label (scope incomplete)" if historical_scope_gap else
             "Relevance to question" if question else "Relevance to hypothesis"): (
                _classify_hypothesis_relevance(record)
                if not question or ("aspirin" in question.casefold() and "fluor" in question.casefold())
                else str(_val(record, "relevance_category") or "Unrecorded").replace("_", " ").capitalize()
            ),
            "Abstract excerpt": content[:320] + ("…" if len(content) > 320 else ""),
        })
    if rows:
        st.markdown("**Relevance classification of retrieved records**")
        st.dataframe(rows, width="stretch", hide_index=True)
    if historical_scope_gap:
        st.caption("The saved labels did not test the specified trial outcome against placebo.")
        return
    st.caption(
        ("Direct evidence coverage for this question: " if question else "Direct hypothesis evidence coverage is tracked independently: ") +
        f"{'found' if direct_evidence_found else 'not found'}. Related literature does not increase this metric."
    )


def _render_query_compound_structures(evidence_package: Any, router: dict | None = None) -> None:
    compound_map = _safe_mapping(_val(evidence_package, "compounds", {}), "evidence_package.compounds")
    if not compound_map:
        return
    st.markdown("#### Query Compounds: Verified 2D Structures")
    for name, bundle in compound_map.items():
        data = _safe_mapping(_val(bundle, "pubchem", {}), "compound.pubchem")
        if data.get("found"):
            parent = (router or {}).get("parent_compound") or (router or {}).get("compound_name")
            render_compound_card({"compound_name": name, "router_result": router if name == parent else {}}, compound_data=data)
        else:
            st.caption(f"{name}: a verified PubChem structure was not resolved for this run.")


def _render_related_study_structures(evidence_package: Any) -> None:
    links = _safe_records(_val(evidence_package, "study_compounds", []), "study_compounds")
    related = _safe_records(_val(evidence_package, "related_studies", []), "related_studies")
    related_ids = {str(_val(record, "record_id", "")) for record in related}
    links = [link for link in links if str(_val(link, "evidence_id", "")) in related_ids]
    if not links:
        return
    st.markdown("#### Related Studies: Identified Compounds & 2D Structures")
    seen: set[tuple[str, str]] = set()
    for link in links:
        key = (str(_val(link, "evidence_id", "")), str(_val(link, "compound_name", "")))
        if key in seen:
            continue
        seen.add(key)
        st.markdown(
            f"**{_val(link, 'compound_name', 'Compound')}** — "
            f"`{_val(link, 'role', 'mentioned')}` in study `{key[0]}` "
            f"(`{_val(link, 'resolution_status', 'unresolved')}`)"
        )
        if _val(link, "smiles"):
            render_compound_card(
                {"compound_name": _val(link, "compound_name")},
                compound_data={
                    "cid": _val(link, "pubchem_cid"),
                    "molecular_formula": _val(link, "molecular_formula"),
                    "molecular_weight": _val(link, "molecular_weight"),
                    "inchikey": _val(link, "inchikey"),
                    "canonical_smiles": _val(link, "smiles"),
                    "pubchem_url": _val(link, "structure_source_url"),
                },
            )
        else:
            st.caption("No verified structure is available for this study-compound link.")


def render_scientific_report(result: Any) -> None:
    """Render the structured scientific research report for Workflow A or Workflow B."""
    status = str(_val(result, "final_execution_status") or _val(result, "status", "UNKNOWN"))
    answer = str(_val(result, "answer", "") or "").strip()
    question = str(_val(result, "question", ""))
    workflow = str(_val(result, "workflow", "B"))
    if status in {"FAILED", "TIMEOUT"}:
        errors = _safe_mapping(_val(result, "stage_errors"), "stage_errors")
        stage = next(iter(errors), "pipeline")
        st.error(f"Execution stopped during {stage}. No scientific conclusion was issued.")
        operation = _val(_val(result, "execution_diagnostics"), "last_operation")
        if operation:
            st.write("Last recorded operation", operation)
        st.write(question)
        st.caption(f"Request {_val(result, 'request_id')} · {status} · {errors.get(stage, 'No details recorded')}")
        return
    compound_name = str(_val(result, "compound_name", "") or "Unresolved")
    compounds = _safe_items(_val(result, "compounds", []), "compounds") or ([compound_name] if compound_name != "Unresolved" else [])
    compound_formula = _val(result, "compound_formula") or "N/A"
    compound_mw = _val(result, "compound_mw")
    intent_type = _val(result, "intent_type") or "N/A"
    router_result = _safe_mapping(_val(result, "router_result"), "router_result")
    source_status = _safe_mapping(_val(result, "source_status"), "source_status")
    ev_pkg = _val(result, "evidence_package") or {}
    tox_contexts = _val(result, "toxicity_contexts") or _val(ev_pkg, "toxicity_contexts", []) or []
    timings = _safe_mapping(_val(result, "stage_timings_ms", {}), "stage_timings_ms")
    total_ms = timings.get("total")
    total_time_str = f"{total_ms / 1000:.2f}s" if isinstance(total_ms, (int, float)) and math.isfinite(total_ms) and total_ms >= 0 else "N/A"
    mw_text = f"{compound_mw:.2f} g/mol" if isinstance(compound_mw, (int, float)) else (str(compound_mw) if compound_mw else "N/A")

    unavailable_sources = [k for k, v in source_status.items() if str(v).upper() in {"UNAVAILABLE", "ERROR", "TIMEOUT"}]
    if unavailable_sources:
        st.info(
            "Provider issue: "
            + ", ".join(f"{src.upper()} ({source_status[src]})" for src in unavailable_sources)
            + "."
        )
    empty_sources = [k for k, v in source_status.items() if str(v).upper() in {"NOT_FOUND", "EMPTY_RESULTS"}]
    if empty_sources:
        st.caption(
            "No matching records for this query: "
            + ", ".join(f"{src.upper()} ({source_status[src]})" for src in empty_sources)
            + "."
        )
    if isinstance(router_result, dict) and router_result.get("is_ambiguous"):
        st.warning(
            f"Routing Ambiguity Notice: {router_result.get('ambiguity_reason') or 'Ambiguous query'} "
            f"— conservatively routed to Workflow {workflow}."
        )

    # =========================================================================
    if isinstance(router_result, dict) and isinstance(router_result.get("research_query"), dict):
        research_query = router_result["research_query"]
        with st.expander("Agent 0 validated research query (deterministic, no model)", expanded=False):
            st.caption(
                f"Schema {research_query.get('schema_version', 'unknown')} · "
                f"{research_query.get('router_version', 'unknown')} · deterministic router, no model call"
            )
            st.json(research_query, expanded=False)
    package = _safe_mapping(_val(result, "evidence_package", None), "evidence_package")
    tool_history = _safe_records(package.get("tool_call_history", []), "tool_call_history")
    if tool_history:
        with st.expander("Agent 1 retrieval trace and search queries", expanded=False):
            mode = package.get("retrieval_mode")
            model_info = package.get("agent1_model") or {}
            st.caption(f"Mode {mode} · model {model_info.get('configured_model')} · sufficiency decided by "
                       f"{model_info.get('sufficiency_decided_by', 'python')}")
            st.dataframe([
                {"#": c.get("sequence"), "Tool": c.get("tool"), "Status": c.get("status"),
                 "Provider": c.get("provider_status"), "Records": len(c.get("record_ids") or []),
                 "Query / target": str((c.get("arguments") or {}).get("query") or (c.get("arguments") or {}).get("compound") or ""),
                 "By": c.get("initiated_by")}
                for c in tool_history
            ], width="stretch", hide_index=True)
            missing_evidence = _safe_items(package.get("missing_evidence"), "package.missing_evidence")
            if missing_evidence:
                st.markdown("**Missing evidence (deterministic):**\n" + "\n".join(f"- {g}" for g in missing_evidence))
    run_config = _val(result, "experiment_config", {}) or {}
    if run_config:
        with st.expander("Model and experiment configuration", expanded=False):
            st.json(run_config, expanded=False)

    # WORKFLOW A — RESEARCH ASSISTANT
    # =========================================================================
    if workflow == "A":
        st.markdown(
            f"""
            <div class="cosin-plain-summary">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                    <span style="font-size: 0.8125rem; font-weight: 700; color: #14746F; letter-spacing: 0.05em; text-transform: uppercase;">
                        WORKFLOW A — INTELLIGENT SCIENTIFIC INFORMATION ASSISTANT
                    </span>
                    <div>{render_status_pill(status)}</div>
                </div>
                <div style="font-size: 0.925rem; color: #2D3748; line-height: 1.6;">
                    <strong>Original Question:</strong> "{escape(question)}"<br/>
                    <strong>Detected Compound(s):</strong> {escape(_safe_join(compounds, 'compounds', empty=compound_name))} &nbsp;|&nbsp;
                    <strong>Elapsed time:</strong> {total_time_str}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        plan = _safe_mapping(_val(ev_pkg, "retrieval_plan"), "retrieval_plan")
        if plan.get("literature_query"):
            st.caption("Workflow A provides source excerpts. No model adjudication was requested.")
        if answer:
            st.markdown(answer)
        else:
            st.warning("No answer was available for the requested field.")
        if plan.get("literature_query"):
            st.markdown("#### Search and source selection")
            st.code(plan["literature_query"], language=None)
            kept = _safe_records(_val(result, "evidence"), "evidence")
            contacted = _safe_records(_val(result, "provider_timings"), "provider_timings")
            st.dataframe([{
                "Provider": provider, "Status": outcome,
                "Adapter calls": sum(_val(t, "provider") == provider for t in contacted),
                "Records retained": sum(_val(r, "provider") == provider for r in kept),
                "Answer excerpts": sum(_val(r, "provider") == provider and bool(_val(_val(r, "metadata"), "lookup_passage"))
                                       for r in kept[:2]),
            } for provider, outcome in source_status.items()], hide_index=True, width="stretch")
            st.caption("A provider can return records that are duplicates or do not answer this specific question.")
        st.markdown("#### Compound Identity & 2D Structure")
        if _safe_mapping(_val(ev_pkg, "compounds"), "evidence_package.compounds"):
            _render_query_compound_structures(ev_pkg)
        else:
            render_compound_card(result)

        # Multi-compound comparison table when 2+ compounds were resolved
        pkg_compounds = _safe_mapping(_val(ev_pkg, "compounds", {}), "evidence_package.compounds")
        if len(pkg_compounds) >= 2:
            st.markdown("#### Multi-Compound Property Comparison")
            comp_rows = []
            for cname, cbundle in pkg_compounds.items():
                pc = _safe_mapping(_val(cbundle, "pubchem", {}), "compound.pubchem")
                comp_rows.append({
                    "Compound": cname,
                    "PubChem CID": pc.get("cid") or "N/A",
                    "Formula": pc.get("molecular_formula") or "N/A",
                    "MW (g/mol)": pc.get("molecular_weight") or "N/A",
                    "XLogP": pc.get("xlogp") if pc.get("xlogp") is not None else "N/A",
                    "TPSA": pc.get("tpsa") if pc.get("tpsa") is not None else "N/A",
                    "InChIKey": pc.get("inchikey") or "N/A",
                })
            st.dataframe(comp_rows, width="stretch", hide_index=True)

        if not plan.get("literature_query"):
            st.markdown("#### Toxicity & Safety Context")
            _render_toxicity_table(tox_contexts)

        st.markdown("#### Direct Source References")
        records = _val(result, "source_records") or _val(result, "evidence") or []
        for idx, rec in enumerate(records, 1):
            title = _val(rec, "title") or _val(rec, "source_title") or "Source Record"
            prov = str(_val(rec, "provider", "")).upper()
            ts = _val(rec, "retrieved_at", "")
            st.markdown(f"{idx}. **[{prov}]** {source_link(rec, title)} *(retrieved: {ts or 'N/A'})*")
        return

    # =========================================================================
    # WORKFLOW B — 17-SECTION RESEARCH INVESTIGATION REPORT
    # =========================================================================
    evs = _val(result, "evidence_validation_score")
    ars = _val(result, "answer_relevance_score")
    relevance_score = _val(result, "relevance_score")
    decision_score = _val(result, "decision_score")
    claims = _safe_records(_val(_val(result, "interpretation"), "claims", []), "interpretation.claims")
    summary_12 = _safe_mapping(_val(_val(result, "interpretation"), "structured_summary", {}), "interpretation.structured_summary")
    evidence_list = _safe_records(_val(result, "evidence", []), "evidence")
    verification = _val(result, "verification")
    judgment = _val(result, "judgment")
    cov = _safe_mapping(_val(ev_pkg, "coverage", {}), "evidence_package.coverage")
    trial = trial_focus(question) if len(compounds) == 1 else None
    scope_gap = bool(trial and (trial.endpoint not in (router_result.get("proposed_effects") or [])
                                or router_result.get("comparator") != "placebo"))
    if scope_gap:
        st.warning(
            f"This saved run missed part of the {trial.name} comparison. Its coverage and claim labels "
            f"cannot establish the {trial.endpoint} result against placebo. The original audit is unchanged."
        )
    retrieval_info = _val(ev_pkg, "agent1_model") or {}
    if _val(retrieval_info, "fallback_used"):
        model_calls = _val(retrieval_info, "successful_model_tool_action_count", 0)
        count = _val(retrieval_info, "deterministic_fallback_action_count", 0)
        st.caption(f"Agent 1 used {model_calls} successful model-selected calls and {count} controller calls.")
        for error in _safe_records(_val(retrieval_info, "model_failures"), "model_failures"):
            st.caption(f"Retrieval {_val(error, 'stage', 'step')} · {_val(error, 'error', 'unavailable')}")
    graph_paths = _safe_items(_val(ev_pkg, "graph_paths", []), "evidence_package.graph_paths")
    graph_edges = _safe_records(_val(ev_pkg, "graph_edges", []), "evidence_package.graph_edges")

    stage_errors = _safe_mapping(_val(result, "stage_errors", {}), "stage_errors")
    interpretation = _val(result, "interpretation")
    raw_response = _safe_mapping(_val(interpretation, "raw_response", {}), "interpretation.raw_response")
    generation_diagnostics = _safe_mapping(
        raw_response.get("agent2_generation_diagnostics", {}), "agent2_generation_diagnostics"
    )
    generation_attempts = _safe_records(generation_diagnostics.get("attempts", []), "agent2_generation_diagnostics.attempts")
    semantic_rejections = [
        reason for attempt in generation_attempts
        for reason in _safe_items(attempt.get("semantic_rejections", []), "agent2.semantic_rejections")
        if isinstance(reason, str) and reason
    ]
    if stage_errors:
        error_names = ", ".join(f"{name}: {str(error)[:180]}" for name, error in stage_errors.items())
        st.error(f"A software or provider stage reported an execution error: {error_names}")
    elif semantic_rejections and not claims:
        st.warning(
            "Agent 2 generated a claim, but the evidence checks rejected it because it did not match the requested "
            f"hypothesis and cited source: {semantic_rejections[0]}"
        )
    elif generation_diagnostics.get("structured_output_failure") or generation_diagnostics.get("model_output_failure"):
        st.warning(
            "Agent 2 output was rejected by the evidence-linked output checks. "
            "This is a model-output validation failure; no scientific approval was granted."
        )
    elif generation_diagnostics.get("model_output_state") == "VALID_EMPTY_CLAIMS":
        st.info("Agent 2 returned a valid empty claims list. The system withheld a conclusion because no evidence-linked claim was available.")

    scientific_verdict_value = str(_val(result, "scientific_verdict", "") or "").upper()
    diagnostics = _val(result, "execution_diagnostics") or {}
    if _val(diagnostics, "judge_output_truncated") or _val(_val(judgment, "raw_response"), "done_reason") in {"length", "max_tokens"}:
        st.warning("The review model stopped before finishing. Its incomplete output cannot authorize an answer.")
    elif judgment and not _val(judgment, "model") and _val(judgment, "claims"):
        st.warning("The Judge model did not return a usable review. The displayed assessments come from the deterministic checks. Approval is blocked.")
    if _val(diagnostics, "retrieval_output_truncated"):
        st.warning("A retrieval model response ended at the token limit. See the Agent 1 trace for recovery details.")
    if _val(result, "actual_answer_approved") is not True:
        answer = ""
    if claims and _val(result, "actual_answer_approved") is not True:
        st.caption("The statements below are drafts for source inspection. No answer was approved.")
    coverage_state = str(_val(cov, "sufficiency_status", "UNKNOWN") or "UNKNOWN").upper()
    if scope_gap:
        st.info("The recorded decision applies to an incomplete search. See the separate Agent 3 references below.")
    elif status.upper() == "ABSTAIN" or scientific_verdict_value in {"NOT_EVALUABLE", "INSUFFICIENT_EVIDENCE"}:
        providers = sorted({str(_val(record, "provider", "unknown")) for record in evidence_list if _val(record, "provider")})
        provider_text = ", ".join(providers) if providers else "provider attribution unavailable"
        missing = _safe_items(_val(cov, "missing_information", []), "coverage.missing_information")
        unresolved = "; ".join(str(item) for item in missing if isinstance(item, str)) or "The required evidence relationship was not established."
        reason = "No valid Agent 2 claim reached review." if not claims else unresolved
        st.info(f"**Why COSIN withheld a conclusion**  \n{reason} Agent 1 retained {len(evidence_list)} "
                f"records ({provider_text}). Retrieval coverage alone cannot authorize a conclusion.")
    if _val(verification, "claim_path_status") in {"PARTIALLY_COMPLETED", "UNAVAILABLE", "FAILED"}:
        st.warning("Independent verification was incomplete. Per-claim support should not be inferred from candidate citations alone.")

    st.markdown(
        f"""
        <div class="cosin-plain-summary">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                <span style="font-size: 0.8125rem; font-weight: 700; color: #14746F; letter-spacing: 0.05em; text-transform: uppercase;">
                    WORKFLOW B — SCIENTIFIC EVIDENCE INVESTIGATION
                </span>
                <div>{render_status_pill(status)}</div>
            </div>
            <div style="font-size: 1.15rem; font-weight: 600; color: #1A202C; margin-bottom: 0.75rem; line-height: 1.4;">
                {escape(answer) if answer else "No approved answer. Review the evidence gaps and execution details below."}
            </div>
            <div class="cosin-fact-grid">
                <div class="cosin-fact-item">
                    <div class="cosin-fact-label">Compound(s)</div>
                    <div class="cosin-fact-val" style="text-transform:capitalize;">{escape(_safe_join(compounds, 'compounds', empty=compound_name))}</div>
                </div>
                <div class="cosin-fact-item">
                    <div class="cosin-fact-label">Primary Formula & Weight</div>
                    <div class="cosin-fact-val">{escape(str(compound_formula))} ({escape(mw_text)})</div>
                </div>
                <div class="cosin-fact-item">
                    <div class="cosin-fact-label">Intent & Duration</div>
                    <div class="cosin-fact-val">{escape(str(intent_type))} ({total_time_str})</div>
                </div>
                <div class="cosin-fact-item">
                    <div class="cosin-fact-label">KG Fallback</div>
                    <div class="cosin-fact-val">{'Triggered' if _val(cov, 'graph_fallback_triggered') else 'Not used'}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### 1. Original Research Question or Claim")
    st.info(question)
    if trial:
        st.markdown("**Trial evidence for inspection**")
        trial_sources = [("Agent 1", evidence_list),
                         ("Agent 3", _safe_records(_val(verification, "hypothesis_records"), "hypothesis_records"))]
        for stage, records in trial_sources:
            record = next((r for r in records if trial.finding(
                str(_val(r, "source_title") or _val(r, "title") or ""),
                str(_val(r, "text") or _val(r, "abstract") or ""), compounds)), None)
            if record:
                excerpt = trial.finding(str(_val(record, "source_title") or _val(record, "title") or ""),
                                        str(_val(record, "text") or _val(record, "abstract") or ""), compounds)
                st.markdown(f"{stage} · {source_link(record)}")
                st.text(excerpt)
                st.caption("This is a quotation from a retrieved abstract. It is separate from the system decision.")
                break
        else:
            st.caption("No complete matching comparison was identified in the retained abstracts.")

    st.markdown("#### 2. Detected Compounds & Biological Entities")
    if _safe_mapping(_val(ev_pkg, "compounds"), "evidence_package.compounds"):
        _render_query_compound_structures(ev_pkg, router_result)
    else:
        render_compound_card(result)
    if trial:
        st.markdown(f"**Trial** {trial.name} · **Outcome** {trial.endpoint} · **Control** placebo")
        if trial.population:
            st.caption(f"Population specified in the question · {trial.population}")
    elif isinstance(router_result, dict):
        st.markdown(
            f"- **Parent / Modification / Position:** {router_result.get('parent_compound') or 'N/A'} / "
            f"{router_result.get('proposed_modification') or 'None'} / "
            f"{router_result.get('modification_position') or 'N/A'} "
            f"(`{router_result.get('structure_resolution_status', 'resolved')}`)\n"
            f"- **Comparator:** {router_result.get('comparator') or 'N/A'}\n"
            f"- **Proposed Effects / Endpoints:** {_safe_join(router_result.get('proposed_effects') or ['None specified'], 'router.proposed_effects')}\n"
            f"- **Targets / Pathways:** {_safe_join(router_result.get('targets_pathways') or ['None explicitly named'], 'router.targets_pathways')}\n"
            f"- **Excipients:** {_safe_join(router_result.get('excipients') or ['None'], 'router.excipients')}\n"
            f"- **Experimental Context Cues:** {_safe_join(router_result.get('experimental_context') or ['None specified'], 'router.experimental_context')}"
        )

    st.markdown("#### 3. Retrieval Strategy & Evidence Coverage")
    if scope_gap:
        st.caption(f"Original coverage label · {coverage_state} · outcome comparison not assessed reliably")
    else:
        st.markdown(f"**Retrieval coverage** `{coverage_state}` · **Compounds covered** {_safe_coverage_compounds(cov)}")
    if trial:
        queries = list(dict.fromkeys(_val(_val(call, "arguments"), "query") for call in tool_history
                                     if _val(call, "status") in {"OK", "EMPTY", "TIMEOUT", "ERROR"}
                                     and _val(_val(call, "arguments"), "query")))
        if queries:
            st.caption("Agent 1 literature searches")
            for query in queries:
                st.code(query, language=None)
    missing_information = _safe_items(_val(cov, "missing_information", []), "coverage.missing_information")
    if missing_information:
        st.caption("Evidence Gaps Detected: " + _safe_join(missing_information, "coverage.missing_information"))
    ranked_source_records = _val(result, "source_records", []) or evidence_list
    _render_hypothesis_relevance(ranked_source_records, bool(_val(cov, "direct_evidence_found", False)),
                                 question=question, historical_scope_gap=scope_gap)

    st.markdown("#### 4. Direct Evidence Findings")
    direct_recs = [r for r in (_safe_records(_val(ev_pkg, "direct_studies", []), "direct_studies") or evidence_list)
                   if _val(cov, "direct_evidence_found") is True and _val(r, "relevance_category") == "EXACT_DIRECT_EVIDENCE"]
    if scope_gap:
        st.caption("Direct evidence was not reliably assessed for this comparison in the saved run.")
    elif direct_recs:
        for r in direct_recs[:5]:
            content = str(_val(r, "content") or _val(r, "text") or "")
            passage = trial.finding(str(_val(r, "title") or ""), content, compounds) if trial else ""
            st.markdown(f"- {source_link(r)}")
            st.caption(passage or plain_passage(content)[:220])
    else:
        st.markdown("*No direct experimental studies answering this question were retrieved.*")
    st.markdown("#### 5. Individual Compound Research Findings")
    indiv_recs = _safe_records(_val(ev_pkg, "individual_compound_studies", []), "individual_compound_studies") or [e for e in evidence_list if _val(e, "evidence_tier") == "individual_compound"]
    if indiv_recs:
        for r in indiv_recs[:5]:
            st.markdown(f"- **[{_val(r, 'compound_name', '')}]** {_val(r, 'title') or _val(r, 'source_title')}")
    else:
        st.markdown("*No separate individual-compound studies listed.*")
    _render_related_study_structures(ev_pkg)

    st.markdown("#### 6. Knowledge Graph Investigation & 7. Relevant Graph Relationships")
    if graph_paths or graph_edges:
        for p in graph_paths[:5]:
            st.markdown(f"- **Path:** `{_safe_join(p, 'graph_path', empty='Path unavailable')}`")
        st.caption(f"Inspect all {len(graph_edges)} traversed provenance edges in the **Knowledge Graph & Entities** tab.")
    else:
        st.markdown("*Knowledge graph fallback was not triggered or no paths were required.*")
    kg_status = _val(ev_pkg, "kg_fallback_status", "")
    if kg_status:
        st.caption(f"Knowledge graph fallback status: `{kg_status}`")

    st.markdown("#### 8. Agent 2 evidence summary · draft for verification")
    if summary_12:
        summary_text = summary_12.get("summary_text") or ""
        if scope_gap and claims:
            st.warning("Historical draft only. The requested outcome was missing from the search scope.")
        if summary_text:
            st.info(summary_text)
        summary_citations = _safe_records(summary_12.get("summary_citations"), "summary_citations")
        if summary_citations:
            citation_map = "; ".join(f"{_val(item, 'ref', 'ref unavailable')} = {_val(item, 'evidence_id', 'ID unavailable')}" for item in summary_citations)
            st.caption(f"Summary citation mapping (Agent 2 reference to stable evidence ID): {citation_map}")
        if summary_12.get("evidence_status") == "INSUFFICIENT_EVIDENCE":
            st.warning("Agent 2 did not turn titles, citation metadata, or unrelated records into scientific findings.")
        summary_entities = summary_12.get("entities_involved") or compounds or [compound_name]
        if isinstance(summary_entities, str):
            summary_entities = [summary_entities]
        counts = _safe_mapping(summary_12.get("direct_vs_indirect_evidence"), "summary.directness")
        st.markdown(
            f"- **Compounds addressed:** {_safe_join(summary_entities, 'summary.entities_involved')}\n"
            f"- **Methods / Models:** {_safe_join(summary_12.get('methods_and_models') or ['Not specified'], 'summary.methods_and_models')}\n"
            f"- **Direct claims** {counts.get('direct_claims', 'N/A')} · **Indirect claims** {counts.get('indirect_claims', 'N/A')}"
        )
        for label, key in (
            ("Evidence limitations", "limitations_and_unresolved"),
        ):
            values = _safe_items(summary_12.get(key), f"summary.{key}")
            if values:
                st.markdown(f"**{label}**")
                for value in values:
                    st.markdown(f"- {value}")
        evidence_basis = _safe_records(summary_12.get("evidence_basis"), "summary.evidence_basis")
        if evidence_basis:
            if all(_val(item, "metadata_only", False) for item in evidence_basis):
                heading = "Available records (metadata only; not used as findings)"
            elif summary_12.get("evidence_status") == "INSUFFICIENT_EVIDENCE":
                heading = "Candidate records reviewed (none used as findings)"
            else:
                heading = "Passages available to Agent 2"
            st.markdown(f"**{heading}**")
            for item in evidence_basis:
                title = _val(item, "title") or "Source record"
                evidence_id = _val(item, "evidence_id") or "ID unavailable"
                compound = _val(item, "compound_name") or "compound not tagged"
                source_record = next((e for e in evidence_list if _val(e, "evidence_id") == evidence_id), item)
                source = source_link(source_record, title)
                compound = _val(source_record, "compound_name") or compound
                st.markdown(f"- `{compound}` · `{evidence_id}` · {source} ({_val(item, 'provider', 'unknown')})")
                quote = trial.finding(str(title), str(_val(source_record, "text") or ""), compounds) if trial else ""
                if quote or _val(item, "excerpt"):
                    st.caption(quote or plain_passage(_val(item, "excerpt")))
    if claims:
        for c in claims:
            refs = _safe_join(_val(c, "evidence_ids", []), "claim.evidence_ids", empty="No evidence IDs")
            st.markdown(f"- **[{_val(c, 'claim_id')}] ({_val(c, 'evidence_directness', 'unknown')})** {_val(c, 'text')}  \n  Evidence: `{refs}`")
    else:
        st.markdown("*No Agent 2 claims formulated.*")

    st.markdown("#### 9. Agent 3 Independent Literature Verification")
    hypothesis_path = _val(verification, "original_hypothesis_search")
    claim_paths = _safe_records(_val(verification, "claim_searches", []), "verification.claim_searches")
    counter_paths = _safe_records(_val(verification, "counter_evidence_searches", []), "verification.counter_evidence_searches")
    original_records = _safe_records(_val(hypothesis_path, "records") or _val(verification, "hypothesis_records"), "original_records")
    reference_groups = [("Agent 1", evidence_list), ("Agent 3 original search", original_records)]
    claim_path_status = _val(verification, "claim_path_status", "")
    for label, path_items in (
        ("Original question or claim", [hypothesis_path] if hypothesis_path else []),
        ("Per-claim independent searches", claim_paths),
        ("Counter-evidence searches", counter_paths),
    ):
        st.markdown(f"**{label}**")
        if not path_items:
            if label.startswith("Per-claim") and claim_path_status == "SKIPPED_NO_VALID_CLAIMS":
                st.caption("Skipped because Agent 2 returned no valid claims.")
            else:
                st.caption("No search recorded for this path.")
        for path in path_items:
            records = _safe_records(_val(path, "records"), "verification.records")
            if path is not hypothesis_path:
                reference_groups.append(("Agent 3 counter-search" if path in counter_paths else "Agent 3 claim search", records))
            repeated = sum(bool(_val(r, "rediscovered_agent1_source")) for r in records)
            st.markdown(
                f"- `{_val(path, 'claim_id') or 'Original question'}` · "
                f"status `{_val(path, 'status', 'UNKNOWN')}` · attempts `{_val(path, 'attempt_count', 0)}` · "
                f"retained `{len(records)}` · filtered out `{len(_safe_items(_val(path, 'rejected_records'), 'rejected'))}`"
            )
            if repeated:
                st.caption(f"{repeated} publication(s) were already cited by Agent 2. They cannot count as independent support.")
            if _val(path, "provider_errors"):
                st.warning("Incomplete search. Provider errors recorded for " + ", ".join(_val(path, "provider_errors")) + ".")
            if _val(path, "query_history", []):
                st.caption("Queries: " + _safe_join(_val(path, "query_history", []), "verification.query_history", empty="none"))
    ext_claims = _safe_records(_val(verification, "claims", []), "verification.claims")
    if not claim_paths:
        reference_groups.extend(("Agent 3 claim search", _safe_records(_val(item, "records"), "claims.records"))
                                for item in ext_claims)
    if ext_claims:
        for ec in ext_claims:
            claim_evidence_ids = _val(ec, "evidence_ids", []) or [
                _val(record, "evidence_id", "") for record in (_val(ec, "records", []) or [])
                if _val(record, "evidence_id", "")
            ]
            st.markdown(
                f"- **Claim {_val(ec, 'claim_id')}:** `{_val(ec, 'status')}` "
                f"(Attempts: {_val(ec, 'attempt_count', 1)}, Records: {len(_safe_items(_val(ec, 'records', []), 'verification.records'))}, "
                f"Supporting: {len(_safe_items(_val(ec, 'supporting_records', []), 'verification.supporting_records'))}, Contradicting: {len(_safe_items(_val(ec, 'contradicting_records', []), 'verification.contradicting_records'))}; "
                f"Evidence IDs: `{_safe_join(claim_evidence_ids, 'verification.claim_evidence_ids', empty='none')}`)"
            )
    elif claim_path_status in {"SKIPPED_AGENT2_FAILURE", "SKIPPED_NO_VALID_CLAIMS"}:
        independent_paths = ([hypothesis_path] if hypothesis_path else []) + list(counter_paths)
        independent_complete = bool(hypothesis_path and counter_paths) and all(
            str(_val(path, "status", "UNAVAILABLE")).upper() in {"RECORDS_FOUND", "NO_RECORDS", "IRRELEVANT"}
            and not _val(path, "provider_errors")
            for path in independent_paths
        )
        if independent_complete:
            st.info(
                "Original hypothesis and counter-evidence searches completed. Per-claim verification was skipped "
                "because Agent 2 did not produce a valid summary or claims."
            )
        else:
            st.warning(
                "Per-claim verification was skipped because Agent 2 did not produce a valid summary or claims; "
                "one or more independent searches were unavailable."
            )
    else:
        st.markdown("*Agent 3 verification records unavailable.*")

    st.markdown("#### 10–11. Agent 1 candidate evidence")
    st.caption("Historical search labels are unreliable for this comparison." if scope_gap else
               "Search-stage labels only. See the claim-specific literature review for source relations.")
    supp_f = _safe_records(_val(ev_pkg, "supporting_findings", []), "supporting_findings")
    contr_f = _safe_records(_val(ev_pkg, "contradicting_findings", []), "contradicting_findings")
    c_sup, c_con = st.columns(2)
    with c_sup:
        st.markdown(f"**Supporting ({len(supp_f)})**")
        for r in supp_f[:4]:
            st.markdown(f"- {_val(r, 'title')}")
    with c_con:
        st.markdown(f"**Contradictory ({len(contr_f)})**")
        for r in contr_f[:4]:
            st.markdown(f"- {_val(r, 'title')}")

    st.markdown("#### 12. Experimental Comparisons")
    if trial and direct_recs and not scope_gap:
        st.caption("See the retrieved trial passage in section 4. Any independent assessment appears below.")
    else:
        _render_experimental_comparisons()
    st.markdown("#### Regulatory & Toxicity Context")
    _render_toxicity_table(tox_contexts)

    st.markdown("#### 13. Claim-Level Verdicts & 14. Relevance / Decision Scores")
    scientific_verdict = _val(result, "scientific_verdict") or _val(judgment, "scientific_verdict", "NOT_EVALUABLE")
    administrative_decision = _val(result, "administrative_decision") or _val(judgment, "administrative_decision") or "NOT_EVALUABLE"
    st.markdown(f"- **Scientific verdict:** `{scientific_verdict}` | **Administrative decision:** `{administrative_decision}`")
    score1, score2 = st.columns(2)
    with score1:
        score_breakdown = _safe_mapping(_val(result, "score_breakdown", {}), "score_breakdown")
        rs_state = _val(result, "relevance_score_status") or _safe_mapping(score_breakdown.get("relevance_score", {}), "relevance_score").get("status", "NOT_EVALUABLE")
        st.metric("Relevance Score (RS)", f"{relevance_score} / 100" if relevance_score is not None else rs_state)
    with score2:
        ds_state = _val(result, "decision_score_status") or _safe_mapping(score_breakdown.get("decision_score", {}), "decision_score").get("status", "NOT_EVALUABLE")
        st.metric("Decision Score (DS)", f"{decision_score} / 100" if decision_score is not None else ds_state)
    st.caption("RS is the deterministic weighted evidence-alignment rubric. DS scores resolved claim outcomes only: supported = 1, partially supported = 0.5, contradicted = 0. MIXED_EVIDENCE is excluded from the denominator and blocks approval. Neither score is a probability of truth.")
    score_data = _safe_mapping(_val(result, "score_breakdown", {}), "score_breakdown")
    st.caption(f"Score method: {_val(score_data, 'method', 'unavailable')}")
    rs_data = _val(score_data, "relevance_score", {}) or {}
    if _val(rs_data, "modification_gate"):
        st.caption(f"RS note: {_val(rs_data, 'modification_gate')}")
    ds_reason = _val(_val(score_data, "decision_score", {}) or {}, "reason")
    if decision_score is None and ds_reason:
        st.caption(f"DS note: {ds_reason}")
    rs_components = _val(result, "rs_components", []) or _val(judgment, "rs_components", []) or []
    if rs_components:
        st.markdown("**RS component assessments**")
        st.dataframe([
            {
                "Component": _val(item, "component_id", ""),
                "Weight": _val(item, "weight", ""),
                "Value (0–4)": _val(item, "value"),
                "Status": _val(item, "assessment_status", ""),
                "Evidence IDs": ", ".join(_val(item, "evidence_ids", []) or []),
                "Rationale": _val(item, "rationale", ""),
            } for item in rs_components
        ], width="stretch", hide_index=True)
    elif _val(rs_data, "components", {}):
        st.json(_val(rs_data, "components", {}))
    if _val(rs_data, "assessed_weight_coverage_pct") is not None:
        st.caption(f"RS assessed-weight coverage: {_val(rs_data, 'assessed_weight_coverage_pct')}% · status `{_val(rs_data, 'status', 'UNKNOWN')}`")
    ds_data = _val(score_data, "decision_score", {}) or {}
    ds_counts = _safe_mapping(_val(ds_data, "counts"), "decision_score.counts")
    if ds_counts:
        st.markdown("**DS outcome counts**")
        st.dataframe([{"Outcome": key, "Claims": value} for key, value in ds_counts.items()], width="stretch", hide_index=True)
        st.caption("Mixed claim IDs: " + _safe_join(_val(ds_data, "mixed_evidence_claim_ids", []), "decision_score.mixed_evidence_claim_ids", empty="none"))
    if evs is not None or ars is not None:
        sc1, sc2 = st.columns(2)
        with sc1:
            st.metric("Overall Evidence Validation Score (EVS)", f"{evs} / 100" if evs is not None else "Not assessed")
        with sc2:
            st.metric("Overall Answer Relevance Score (ARS)", f"{ars} / 100" if ars is not None else "Not assessed")
        st.caption(
            "EVS and ARS are operational quality and relevance indicators, NOT probabilities of truth or clinical accuracy. "
            "Contradictory evidence always overrides high scores."
        )
    j_claims = _val(judgment, "claims", []) or []
    for jc in j_claims:
        cid = _val(jc, "claim_id", "")
        verdict = _val(jc, "claim_verdict", "INSUFFICIENT_EVIDENCE")
        dec = _val(jc, "decision", "UNKNOWN")
        c_evs = _val(jc, "evidence_validation_score", 0)
        c_ars = _val(jc, "answer_relevance_score", 0)
        ars_st = _val(jc, "ars_status", "SCORED")
        rat = _val(jc, "rationale", "")
        st.markdown(
            f"""
            <div style="background-color:#FFFFFF;border:1px solid #E2E8F0;border-left:4px solid #14746F;border-radius:6px;padding:0.75rem 1rem;margin-bottom:0.6rem;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;">
                    <span><strong>Claim {cid}</strong> &nbsp; {_verdict_badge_html(verdict)} &nbsp; <code>{dec}</code></span>
                    <span style="font-size:0.8rem;color:#4A5568;">EVS: <strong>{c_evs}/100</strong> &nbsp;|&nbsp; ARS: <strong>{c_ars}/100</strong> (<code>{ars_st}</code>)</span>
                </div>
                <div style="font-size:0.875rem;color:#2D3748;">{rat}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        relations = _val(jc, "evidence_relations", []) or []
        if relations:
            st.caption("Source relations: " + "; ".join(
                f"{_val(rel, 'evidence_id', '')}: {_val(rel, 'relation', '')} — {_val(rel, 'rationale', '')}"
                for rel in relations
            ))

    st.markdown("#### Mandatory Scientific Evidence Audit")
    audit_items = _val(result, "scientific_audit", []) or _val(judgment, "scientific_audit", []) or []
    if audit_items:
        st.dataframe([
            {
                "Check": _val(item, "audit_item", ""),
                "Status": _val(item, "status", ""),
                "Expected": _val(item, "expected", ""),
                "Observed": _val(item, "observed", ""),
                "Evidence IDs": ", ".join(_val(item, "evidence_ids", []) or []),
                "Rationale": _val(item, "rationale", ""),
            } for item in audit_items
        ], width="stretch", hide_index=True)
    else:
        st.warning("The mandatory scientific evidence audit was not completed; approval is blocked.")

    st.markdown("#### 15. Final Scientific Assessment")
    st.markdown(f"**Final Status:** `{status}` — {answer or 'No answer approved.'}")

    st.markdown("#### 16. Limitations & Missing Experiments")
    lim_items = _safe_items(_val(cov, "missing_information", []), "coverage.missing_information")
    lim_items.extend(_safe_items(_val(judgment, "reasons", []), "judgment.reasons"))
    lim_items.extend(_safe_items(_val(verification, "warnings", []), "verification.warnings"))
    for item in lim_items:
        st.markdown(f"- {item}")

    st.markdown("#### 17. Complete References")
    st.caption("Retained sources across retrieval and verification. A reference may be a candidate only.")
    for idx, (ev, stages) in enumerate(references(reference_groups), 1):
        st.markdown(f"{idx}. {source_link(ev)} · {', '.join(stages)}")
