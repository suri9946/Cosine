"""COSIN — Scientific Drug Research and Evidence Analysis Platform.

Main Streamlit Application Entry Point.
Desktop-first, light-themed, professional scientific research workspace.
"""

import os
from typing import Any
import streamlit as st

# Set Streamlit page config as first Streamlit call
st.set_page_config(
    page_title="COSIN — Scientific Drug Research & Evidence Analysis",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

from ui.theme import CUSTOM_CSS, render_status_pill
from ui.tracker import render_progress_tracker
from ui.report import render_scientific_report
from ui.evidence import render_evidence_panel, render_agent_details_inspection
from ui.graph_view import render_knowledge_graph_panel
from ui.history import render_research_history_page
from ui.system_status import render_system_status_page
from ui.sources import render_sources_page


# Inject custom styling for light scientific theme
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def init_session_state() -> None:
    """Initialize application session state keys."""
    if st.session_state.pop("open_history", False):
        st.session_state["nav_page"] = "New Research"
    if "stage_states" not in st.session_state:
        st.session_state["stage_states"] = {
            "agent0": {"status": "WAITING", "timing_ms": 0, "details": {}},
            "agent1": {"status": "WAITING", "timing_ms": 0, "details": {}},
            "agent2": {"status": "WAITING", "timing_ms": 0, "details": {}},
            "agent3": {"status": "WAITING", "timing_ms": 0, "details": {}},
            "agent4": {"status": "WAITING", "timing_ms": 0, "details": {}},
        }
    if "current_run" not in st.session_state:
        st.session_state["current_run"] = None
    if "is_running" not in st.session_state:
        st.session_state["is_running"] = False
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "New Research"
    if "question_input_text" not in st.session_state:
        st.session_state["question_input_text"] = ""


def reset_stage_states() -> None:
    """Reset stages to waiting state before execution."""
    st.session_state["stage_states"] = {
        "agent0": {"status": "WAITING", "timing_ms": 0, "details": {}},
        "agent1": {"status": "WAITING", "timing_ms": 0, "details": {}},
        "agent2": {"status": "WAITING", "timing_ms": 0, "details": {}},
        "agent3": {"status": "WAITING", "timing_ms": 0, "details": {}},
        "agent4": {"status": "WAITING", "timing_ms": 0, "details": {}},
    }


def _run_attr(run: Any, key: str, default: Any = None) -> Any:
    if run is None:
        return default
    if isinstance(run, dict):
        return run.get(key, default)
    return getattr(run, key, default)


def render_sidebar() -> str:
    """Render the application sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding-top: 0.5rem; margin-bottom: 1.25rem;">
                <div class="cosin-brand">COSIN</div>
                <div class="cosin-subtitle">Scientific Drug Research & Evidence Analysis</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav_options = [
            "New Research",
            "Saved Experiment Replay",
            "Results Dashboard",
            "Research History",
            "Scientific Sources",
            "System Status",
            "Settings",
        ]

        choice = st.radio(
            "Navigation",
            options=nav_options,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.divider()

        if choice not in {"Saved Experiment Replay", "Scientific Sources"}:
            st.session_state.pop("replay_run", None)
        run = st.session_state.get("replay_run") or st.session_state.get("current_run")
        if choice == "Saved Experiment Replay":
            run = None
        if run:
            comp = _run_attr(run, "compound_name") or "Unresolved"
            cid = _run_attr(run, "compound_cid") or "N/A"
            formula = _run_attr(run, "compound_formula") or "N/A"
            wf = _run_attr(run, "workflow") or "B"
            scope_html = (
                f'<strong style="color: #1A202C;">Active Target Scope</strong><br/>'
                f'Compound: <strong style="text-transform:capitalize;">{comp}</strong><br/>'
                f'PubChem CID: <code>{cid}</code><br/>'
                f'Formula: <code>{formula}</code><br/>'
                f'Workflow: <strong>{wf}</strong>'
            )
        else:
            scope_html = (
                '<strong style="color: #1A202C;">Multi-Drug Live Scope</strong><br/>'
                'Submit a research query to begin.<br/>'
                'Sources: PubChem, DailyMed, PubMed, Europe PMC, FDA IID'
            )

        st.markdown(
            f"""
            <div style="font-size: 0.8125rem; color: #5A6A80; background-color: #F8F9FA; border: 1px solid #E2E8F0; border-radius: 6px; padding: 0.75rem;">
                {scope_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(
            "Evidence retrieval and model assessments are scientific research aids; "
            "they do not establish clinical accuracy or medical safety."
        )

        return choice


def render_settings_page() -> None:
    """Render the settings view."""
    st.markdown("### Platform Settings & Configuration")
    st.caption("Inspect and configure evidence retrieval limits and literature connector parameters.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Retrieval & Model Configuration")
        st.session_state["retrieval_limit"] = st.slider(
            "Top-K Evidence Candidates (Agent 1)", min_value=3, max_value=10,
            value=st.session_state.get("retrieval_limit", 5), step=1)
        st.caption("Maximum records retained for the next investigation, ranked by relevance category, provider and query overlap.")

        st.text_input("Chemistry Model Target", value="ChemLLM-7B-Chat-GGUF:Q4_K_M", disabled=True)
        st.text_input("Quality Review Model Target", value="llama3.2:3b", disabled=True)

    with col2:
        st.markdown("#### External Literature Connectors")
        st.text_input("PubMed E-utilities Endpoint", value="https://eutils.ncbi.nlm.nih.gov", disabled=True)
        st.text_input("Europe PMC REST Endpoint", value="https://www.ebi.ac.uk/europepmc", disabled=True)
        st.markdown(
            """
            <div style="font-size: 0.8125rem; color: #5A6A80; margin-top: 0.5rem;">
                NCBI credentials are read securely from local <code>.env</code> file.<br/>
                Public rate limits (3 requests/sec) are enforced by default.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_new_research_page() -> None:
    """Render the primary question input and research execution page."""
    st.markdown(
        """
        <div style="margin-bottom: 1.25rem;">
            <div class="cosin-brand">COSIN</div>
            <div class="cosin-subtitle">Scientific Drug Research & Evidence Analysis</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Prompt suggestions
    st.markdown(
        "<span style='font-size: 0.825rem; font-weight: 600; color: #5A6A80;'>EXAMPLE SCIENTIFIC INQUIRIES:</span>",
        unsafe_allow_html=True,
    )
    s_col1, s_col2, s_col3 = st.columns([1, 1, 1.2])
    with s_col1:
        if st.button("🧪 Compound Lookup (Workflow A)", width="stretch"):
            st.session_state["question_input_text"] = "What is aspirin?"
            st.rerun()
    with s_col2:
        if st.button("⚙️ Mechanism Investigation (Workflow B)", width="stretch"):
            st.session_state["question_input_text"] = "What is the mechanism of action of ibuprofen?"
            st.rerun()
    with s_col3:
        if st.button("🧬 Hypothesis Verification (Workflow B)", width="stretch"):
            st.session_state["question_input_text"] = "Adding a fluorine group to aspirin improves anti-inflammatory activity."
            st.rerun()

    # Question Input
    question = st.text_area(
        "Scientific Research Question",
        value=st.session_state.get("question_input_text", ""),
        placeholder="Ask a scientific question about a drug, its chemistry, pharmacology or mechanisms...",
        height=95,
        label_visibility="collapsed",
    )

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        submit = st.button("🔍 Submit Research", type="primary", width="stretch", disabled=st.session_state["is_running"])

    tracker_placeholder = st.empty()
    result_placeholder = st.empty()

    # Pre-render existing tracker state
    with tracker_placeholder.container():
        render_progress_tracker(st.session_state["stage_states"])

    # If already have a current run, render its result
    # A valid submission will render its new result below. Skip rendering the
    # previous result on that same Streamlit pass, or its widgets (including
    # Knowledge Graph selectboxes) are created twice with identical IDs.
    if (st.session_state["current_run"] and not st.session_state["is_running"]
            and not (submit and question.strip())):
        with result_placeholder.container():
            t1, t2, t3, t4 = st.tabs([
                "📋 Research Findings & Summary",
                "📚 Evidence & Literature Provenance",
                "🕸️ Knowledge Graph & Entities",
                "🛡️ Quality Review & Pipeline Telemetry",
            ])
            with t1:
                render_scientific_report(st.session_state["current_run"])
            with t2:
                render_evidence_panel(st.session_state["current_run"])
            with t3:
                render_knowledge_graph_panel(st.session_state["current_run"])
            with t4:
                render_agent_details_inspection(st.session_state["current_run"])

    # Handle submission
    if submit:
        if not question.strip():
            st.warning("Please enter a scientific research question to begin analysis.")
            return

        st.session_state["is_running"] = True
        st.session_state["current_run"] = None
        reset_stage_states()

        tracker_placeholder.empty()
        with tracker_placeholder.container():
            render_progress_tracker(st.session_state["stage_states"])

        try:
            with st.status("Starting research…", expanded=True) as status_box:
                clock = st.empty()
                def show_elapsed(stage, elapsed, stage_elapsed, remaining):
                    clock.info(f"{stage.title()} · {stage_elapsed:.0f} s in this stage · "
                               f"{elapsed:.0f} s total · up to {remaining:.0f} s before timeout")

                # Define real-time progress callback
                def on_stage_progress(stage: str, status: str, details: Any = None):
                    if stage in st.session_state["stage_states"]:
                        st.session_state["stage_states"][stage]["status"] = status
                        if details:
                            st.session_state["stage_states"][stage]["details"] = details
                            if "timing_ms" in details:
                                st.session_state["stage_states"][stage]["timing_ms"] = details["timing_ms"]

                    if stage == "agent0":
                        if status == "completed":
                            wf = details.get("workflow", "B") if details else "B"
                            comp = details.get("compound_name", "") if details else ""
                            st.write(f"🧭 **Stage 0 Complete:** Routed to Workflow **{wf}** (Compound: `{comp or 'unspecified'}`).")
                    elif stage == "agent1":
                        if status == "running":
                            st.write("🔍 **Stage 1 (Retrieval Orchestrator)** Selecting sources and retrieving records…")
                        elif status == "completed":
                            cnt = details.get("candidates_count", 0) if details else 0
                            t_ms = details.get("timing_ms", 0) if details else 0
                            st.write(f"✅ **Stage 1 Complete:** Retrieved {cnt} ranked SourceRecord(s) in {t_ms}ms.")
                    elif stage == "agent2":
                        if status == "running":
                            st.write("🧪 **Stage 2 (Chemistry & Pharmacology):** ChemLLM formulating evidence-grounded claims...")
                        elif status == "completed":
                            claims_cnt = len(details.get("claims", [])) if details else 0
                            t_ms = details.get("timing_ms", 0) if details else 0
                            st.write(f"✅ **Stage 2 Complete:** Formulated {claims_cnt} claim(s) mapped to evidence in {t_ms}ms.")
                    elif stage == "agent3":
                        if status == "running":
                            st.write("Stage 3 (Literature Verification): Searching PubMed and Europe PMC...")
                        elif status in {"completed", "needs_attention"}:
                            t_ms = details.get("timing_ms", 0) if details else 0
                            verification_status = details.get("status", "") if details else ""
                            if verification_status == "HYPOTHESIS_SEARCH_COMPLETED":
                                st.write(f"Stage 3: Hypothesis-level search completed; claim verification was skipped ({t_ms}ms).")
                            elif verification_status == "CLAIM_VERIFICATION_COMPLETED":
                                st.write(f"Stage 3 Complete: Every Agent 2 claim was independently searched ({t_ms}ms).")
                            else:
                                st.write(f"Stage 3 Partial: Verification status {verification_status or 'unavailable'} ({t_ms}ms).")
                    elif stage == "agent4":
                        if status == "running":
                            st.write("⚖️ **Stage 4 (Scientific Judge):** Running contradiction checks & fail-closed safety review...")
                        elif status == "completed":
                            dec = details.get("final_status", "Evaluated") if details else "Evaluated"
                            t_ms = details.get("timing_ms", 0) if details else 0
                            st.write(f"✅ **Stage 4 Complete:** Quality review decision: **{dec}** in {t_ms}ms.")

                    tracker_placeholder.empty()
                    with tracker_placeholder.container():
                        render_progress_tracker(st.session_state["stage_states"])

                from ui.execution import run_interactive
                run_result = run_interactive(question.strip(), on_stage_progress, show_elapsed,
                                             top_k=st.session_state.get("retrieval_limit", 5))
                clock.empty()
                st.session_state["current_run"] = run_result
                failed = run_result.get("technical_execution_failure")
                status_box.update(
                    label=f"Execution status — {run_result['status']}",
                    state="error" if failed else "complete",
                    expanded=bool(failed),
                )

        except Exception as exc:
            for state in st.session_state["stage_states"].values():
                if state["status"].lower() == "running":
                    state.update(status="failed", details={"error": type(exc).__name__})
            st.error(f"Research stopped ({type(exc).__name__}). No new answer was approved.")
        finally:
            st.session_state["is_running"] = False
            if not st.session_state.get("current_run"):
                for state in st.session_state["stage_states"].values():
                    if state["status"].lower() == "running":
                        state.update(status="failed", details={"error": "Execution interrupted"})

        # Render final results
        tracker_placeholder.empty()
        with tracker_placeholder.container():
            render_progress_tracker(st.session_state["stage_states"])

        if st.session_state["current_run"]:
            result_placeholder.empty()
            with result_placeholder.container():
                t1, t2, t3, t4 = st.tabs([
                    "📋 Research Findings & Summary",
                    "📚 Evidence & Literature Provenance",
                    "🕸️ Knowledge Graph & Entities",
                    "🛡️ Quality Review & Pipeline Telemetry",
                ])
                with t1:
                    render_scientific_report(st.session_state["current_run"])
                with t2:
                    render_evidence_panel(st.session_state["current_run"])
                with t3:
                    render_knowledge_graph_panel(st.session_state["current_run"])
                with t4:
                    render_agent_details_inspection(st.session_state["current_run"])


def on_select_historical_run(run_data: dict[str, Any]) -> None:
    """Callback to switch view and inspect a historical run."""
    st.session_state["current_run"] = run_data
    reset_stage_states()
    states = st.session_state["stage_states"]
    for state in states.values():
        state["status"] = "NOT_RECORDED"
    for item in run_data.get("execution_path") or []:
        if not isinstance(item, dict) or item.get("stage") not in states:
            continue
        stage = item["stage"]
        details = {k: v for k, v in {"message": item.get("reason"), "error": item.get("error")}.items() if v}
        if stage == "agent0":
            details.update({key: run_data.get(key) for key in ("workflow", "compound_name", "intent_type", "router_result")})
        elif stage == "agent1":
            details.update(evidence=run_data.get("evidence") or [], source_status=run_data.get("source_status"),
                           provider_timings=run_data.get("provider_timings") or [])
        elif stage == "agent2":
            details.update(claims=(run_data.get("interpretation") or {}).get("claims") or [])
        elif stage == "agent3":
            details.update(verification=run_data.get("verification") or {})
        elif stage == "agent4":
            details.update(final_status=run_data.get("status"), judgment=run_data.get("judgment") or {})
        states[stage].update(status=item.get("status") or "NOT_RECORDED",
                             timing_ms=(run_data.get("stage_timings_ms") or {}).get(stage, 0),
                             details=details)
    st.session_state["open_history"] = True
    st.rerun()


def main() -> None:
    """Application main controller."""
    init_session_state()
    nav_page = render_sidebar()

    if nav_page == "New Research":
        render_new_research_page()
    elif nav_page == "Saved Experiment Replay":
        from ui.saved_replay import render_saved_replay
        render_saved_replay()
    elif nav_page == "Results Dashboard":
        from ui.results_dashboard import render_results_dashboard
        render_results_dashboard()
    elif nav_page == "Research History":
        render_research_history_page(on_select_run=on_select_historical_run)
    elif nav_page == "Scientific Sources":
        render_sources_page(st.session_state.get("replay_run") or st.session_state.get("current_run"))
    elif nav_page == "System Status":
        render_system_status_page()
    elif nav_page == "Settings":
        render_settings_page()


if __name__ == "__main__":
    main()

