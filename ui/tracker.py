"""COSIN Stage Execution Progress Tracker.

Renders real execution progress across Agent 0 (Routing) and Stages 1-4.
"""

from typing import Any
import streamlit as st
from ui.theme import render_status_pill


STAGE_METADATA = {
    "agent0": {
        "title": "Stage 0: Intent Detection & Query Routing",
        "description": "Deterministic rule-based routing to Workflow A (Assistant) or Workflow B (Investigation)",
    },
    "agent1": {
        "title": "Stage 1: Multi-Source Retrieval Orchestrator",
        "description": "Live retrieval, normalization, deduplication & ranking (PubChem, DailyMed, PubMed, Europe PMC, FDA IID)",
    },
    "agent2": {
        "title": "Stage 2: Chemistry & Pharmacology Analysis",
        "description": "Evidence-grounded claim formulation using ChemLLM (7B Q4_K_M)",
    },
    "agent3": {
        "title": "Stage 3: Scientific Literature Verification",
        "description": "Cross-verification against NCBI PubMed and Europe PMC (up to 5 query attempts)",
    },
    "agent4": {
        "title": "Stage 4: Scientific Quality Review",
        "description": "Evidence-backed claim outcomes, RS/DS scoring & mandatory scientific audit",
    },
}


def render_progress_tracker(stage_states: dict[str, dict[str, Any]]) -> None:
    """Render the vertical progress tracker across Stage 0 and Stages 1-4."""
    st.markdown("### Research Pipeline Execution")
    st.caption("Real-time telemetry from COSIN routing and scientific validation stages.")

    for stage_id, meta in STAGE_METADATA.items():
        state = stage_states.get(stage_id, {"status": "WAITING", "timing_ms": 0, "details": {}})
        status = str(state.get("status", "WAITING")).upper()
        timing_ms = state.get("timing_ms")
        details = state.get("details", {}) or {}
        error = state.get("error") or details.get("error")
        if not error and status == "FAILED":
            error = details.get("message")

        css_class = status.lower()
        timing_str = f" • {timing_ms} ms" if timing_ms else ""
        with st.container():
            st.markdown(
                f"""
                <div class="stage-box {css_class}">
                    <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                        <div>
                            <div style="font-weight: 600; font-size: 0.95rem; color: #1A202C;">
                                {meta['title']}
                            </div>
                            <div style="font-size: 0.8125rem; color: #5A6A80; margin-top: 0.2rem;">
                                {meta['description']}{timing_str}
                            </div>
                        </div>
                        <div>
                            {render_status_pill(status)}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if status in {"RUNNING", "COMPLETED", "NEEDS_ATTENTION", "FAILED", "SKIPPED"}:
                _render_stage_subdetails(stage_id, status, details, error)


def _render_stage_subdetails(stage_id: str, status: str, details: dict[str, Any], error: str | None) -> None:
    error = error or details.get("error")
    if not error and status == "FAILED":
        error = details.get("message")
    if error:
        st.error(f"Stage Exception: {error}")
        if details.get("message"):
            st.caption(f"Details: {details['message']}")
        return

    if status == "SKIPPED":
        msg = details.get("message", "Bypassed for Workflow A (Research Assistant).")
        st.caption(f"↳ {msg}")
        return

    if stage_id == "agent0" and details:
        wf = details.get("workflow", "B")
        comp = details.get("compound_name") or "unspecified"
        intent = details.get("intent_type") or "UNKNOWN"
        ambig = details.get("is_ambiguous", False)
        ambig_badge = " | <strong>Ambiguous:</strong> Yes (conservative Workflow B)" if ambig else ""
        st.markdown(
            f"""
            <div style="font-size: 0.8125rem; color: #2D3748; margin-left: 0.75rem; margin-bottom: 0.75rem;">
                <strong>Workflow:</strong> <code>{wf}</code> &nbsp;|&nbsp;
                <strong>Compound:</strong> <code>{comp}</code> &nbsp;|&nbsp;
                <strong>Intent:</strong> <code>{intent}</code>{ambig_badge}
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif stage_id == "agent1":
        candidates = details.get("candidates_count") or len(details.get("evidence", []))
        src_status = details.get("source_status") or {}
        status_str = ", ".join(f"{k}: {v}" for k, v in src_status.items()) if src_status else "Retrieved"
        st.markdown(
            f"""
            <div style="font-size: 0.8125rem; color: #2D3748; margin-left: 0.75rem; margin-bottom: 0.75rem;">
                <strong>Ranked SourceRecords:</strong> {candidates} &nbsp;|&nbsp;
                <strong>Adapters:</strong> {status_str}
            </div>
            """,
            unsafe_allow_html=True,
        )
        provider_timings = details.get("provider_timings", []) or []
        if provider_timings:
            st.caption("Sequential provider-adapter timings (includes each adapter call and its response parsing):")
            st.dataframe([
                {
                    "#": item.get("sequence"),
                    "Provider": item.get("provider"),
                    "Operation": item.get("operation"),
                    "Time (ms)": item.get("elapsed_ms"),
                    "Outcome": item.get("outcome"),
                    "Calls": item.get("adapter_call_count"),
                    "Retries": item.get("retry_count"),
                    "Records": item.get("record_count"),
                    "Query": item.get("query"),
                }
                for item in provider_timings
            ], width="stretch", hide_index=True)

    elif stage_id == "agent2":
        claims = details.get("claims", [])
        if claims:
            st.markdown(
                f"""
                <div style="font-size: 0.8125rem; color: #2D3748; margin-left: 0.75rem; margin-bottom: 0.75rem;">
                    <strong>Formulated Scientific Claims:</strong> {len(claims)} claim(s) mapped to SourceRecord IDs.
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif status == "NEEDS_ATTENTION":
            interpretation = details.get("interpretation")
            structured = (
                interpretation.get("structured_summary", {}) if isinstance(interpretation, dict)
                else getattr(interpretation, "structured_summary", {})
            ) or {}
            state = structured.get("model_output_state")
            failure = structured.get("model_output_failure")
            if state == "VALID_EMPTY_CLAIMS":
                st.warning("ChemLLM returned a valid empty claims array; no finding is supported by the selected evidence.")
            elif failure:
                st.warning(f"No Agent 2 claims were accepted: {failure}")
            else:
                st.warning("No evidence-grounded Agent 2 claims were accepted; an evidence-gap summary was returned.")

    elif stage_id == "agent3":
        verification = details.get("verification", {})
        paths = []
        if isinstance(verification, dict):
            hypothesis = verification.get("original_hypothesis_search")
            if hypothesis:
                paths.append(hypothesis)
            paths.extend(verification.get("counter_evidence_searches", []) or [])
            paths.extend(verification.get("claim_searches", []) or [])
        else:
            hypothesis = getattr(verification, "original_hypothesis_search", None)
            if hypothesis:
                paths.append(hypothesis)
            paths.extend(getattr(verification, "counter_evidence_searches", []) or [])
            paths.extend(getattr(verification, "claim_searches", []) or [])
        record_count = sum(
            len(path.get("records", []) if isinstance(path, dict) else getattr(path, "records", []))
            for path in paths
        )
        claim_path_status = (
            verification.get("claim_path_status", "") if isinstance(verification, dict)
            else getattr(verification, "claim_path_status", "")
        )
        st.markdown(
            f"""
            <div style="font-size: 0.8125rem; color: #2D3748; margin-left: 0.75rem; margin-bottom: 0.75rem;">
                <strong>NCBI PubMed & Europe PMC:</strong> {record_count} candidate literature citation(s) retrieved.
            </div>
            """,
            unsafe_allow_html=True,
        )
        if claim_path_status in {"SKIPPED_NO_VALID_CLAIMS", "SKIPPED_AGENT2_FAILURE", "NOT_RUN_NO_AGENT2_CLAIMS"}:
            hypothesis = (
                verification.get("original_hypothesis_search") if isinstance(verification, dict)
                else getattr(verification, "original_hypothesis_search", None)
            )
            counter_paths = (
                (verification.get("counter_evidence_searches", []) or []) if isinstance(verification, dict)
                else (getattr(verification, "counter_evidence_searches", []) or [])
            )
            independent_paths = ([hypothesis] if hypothesis else []) + list(counter_paths)
            independent_complete = bool(independent_paths) and all(
                str(path.get("status", "UNAVAILABLE") if isinstance(path, dict) else getattr(path, "status", "UNAVAILABLE")).upper()
                in {"RECORDS_FOUND", "NO_RECORDS"}
                for path in independent_paths
            )
            if independent_complete:
                st.caption(
                    "Hypothesis-level retrieval completed. Per-claim verification was skipped because Agent 2 "
                    "returned no valid evidence-grounded claims."
                )
            else:
                st.warning(
                    "Per-claim verification was skipped because Agent 2 returned no valid claims; one or more "
                    "independent searches were partial or unavailable."
                )
        elif claim_path_status == "CLAIM_VERIFICATION_COMPLETED":
            st.success("Independent verification searches completed for every Agent 2 claim.")
        elif claim_path_status in {"PARTIALLY_COMPLETED", "UNAVAILABLE", "FAILED"}:
            st.warning(f"Agent 3 claim verification status: {claim_path_status}.")

    elif stage_id == "agent4":
        judgment = details.get("judgment")
        if judgment:
            decisions = judgment.get("claims", []) if isinstance(judgment, dict) else getattr(judgment, "claims", [])
            st.markdown(
                f"""
                <div style="font-size: 0.8125rem; color: #2D3748; margin-left: 0.75rem; margin-bottom: 0.75rem;">
                    <strong>Scientific Judge Decision:</strong> {details.get('final_status', 'Evaluated')} ({len(decisions)} claims evaluated).
                </div>
                """,
                unsafe_allow_html=True,
            )
