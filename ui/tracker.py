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
        "description": "Independent judgment, claim-level EVS/ARS scoring & fail-closed rule audit",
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
        error = state.get("error")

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
    if error:
        st.error(f"Stage Exception: {error}")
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

    elif stage_id == "agent3":
        verification = details.get("verification", {})
        v_claims = verification.get("claims", []) if isinstance(verification, dict) else getattr(verification, "claims", [])
        record_count = sum(len(c.get("records", []) if isinstance(c, dict) else getattr(c, "records", [])) for c in v_claims)
        st.markdown(
            f"""
            <div style="font-size: 0.8125rem; color: #2D3748; margin-left: 0.75rem; margin-bottom: 0.75rem;">
                <strong>NCBI PubMed & Europe PMC:</strong> {record_count} candidate literature citation(s) retrieved.
            </div>
            """,
            unsafe_allow_html=True,
        )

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
