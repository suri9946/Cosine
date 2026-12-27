"""Saved historical-results dashboard; this module performs no live calls."""
from __future__ import annotations

import streamlit as st
from pathlib import Path

from agents.build_final_submission import collect_runs


def load_saved_runs() -> list[dict]:
    return collect_runs()


def render_results_dashboard() -> None:
    st.markdown("## Results and Evaluation")
    st.caption("Saved historical records only. This view does not call Ollama or external providers.")
    st.warning("Scientific expert validation is unavailable. The saved questions are development cases; RS/DS are not scientific accuracy. Missing metrics are shown as N/A.")
    try:
        rows = load_saved_runs()
    except Exception as exc:
        st.error(f"Saved experiment records could not be loaded: {type(exc).__name__}: {exc}")
        return
    if not rows:
        st.info("No saved historical experiments were found. The dashboard is ready and can be regenerated when records are available.")
        return
    import pandas as pd
    frame = pd.DataFrame(rows)
    cards = st.empty()
    with st.expander("Project overview and COSIN architecture"):
        st.write("COSIN routes, retrieves, interprets, independently verifies and reviews evidence in five separate agent stages. The workflow can abstain when source-linked evidence is insufficient.")
        st.dataframe(pd.DataFrame([{"Agent":"Agent 0","Role":"Deterministic query routing"},{"Agent":"Agent 1","Role":"Evidence retrieval and knowledge graph fallback"},{"Agent":"Agent 2","Role":"Evidence-linked interpretation"},{"Agent":"Agent 3","Role":"Independent and counter-evidence literature search"},{"Agent":"Agent 4","Role":"Scientific claim review and administrative gate"}]),hide_index=True,width="stretch")
    with st.expander("Filters", expanded=True):
        c1,c2,c3,c4,c5 = st.columns(5)
        experiment = c1.selectbox("Experiment ID", ["All"] + sorted(frame["experiment_id"].unique().tolist()))
        model = c2.selectbox("Model configuration", ["All"] + sorted(frame["model_configuration"].dropna().unique().tolist()))
        workflow = c3.selectbox("Workflow", ["All"] + sorted(frame["workflow"].dropna().unique().tolist()))
        case = c4.selectbox("Query", ["All"] + sorted(frame["case_id"].dropna().unique().tolist()))
        mode = c5.selectbox("Mode", ["All"] + sorted(frame["mode"].dropna().unique().tolist()))
        outcome = st.selectbox("Execution filter", ["All", "Completed", "Failed", "Technical failure", "Abstained"])
    filtered = frame.copy()
    for field,value in (("experiment_id",experiment),("model_configuration",model),("workflow",workflow),("case_id",case),("mode",mode)):
        if value != "All": filtered = filtered[filtered[field] == value]
    if outcome == "Completed": filtered=filtered[filtered["final_status"].isin(["COMPLETED","APPROVED","APPROVED_WITH_LIMITATIONS"])]
    elif outcome == "Failed": filtered=filtered[filtered["final_status"].isin(["FAILED","TIMEOUT","EMPTY_OUTPUT"])]
    elif outcome == "Technical failure": filtered=filtered[filtered["technical_failure"] == True]
    elif outcome == "Abstained": filtered=filtered[filtered["abstained"] == True]
    with cards.container():
        col1,col2,col3,col4 = st.columns(4)
        col1.metric("Matching executions", len(filtered))
        col2.metric("Development cases", filtered["case_id"].nunique())
        col3.metric("Completed status", int(filtered["final_status"].isin(["COMPLETED","APPROVED","APPROVED_WITH_LIMITATIONS"]).sum()))
        col4.metric("Expert reviewed", "N/A")
    x1,x2 = st.columns(2)
    with x1:
        st.markdown("### Historical latency")
        latency=filtered.dropna(subset=["total_seconds"])
        if latency.empty: st.info("Latency: N/A")
        else: st.bar_chart(latency.set_index("run_id")["total_seconds"],y_label="seconds")
    with x2:
        st.markdown("### Latest Q003 agent timing")
        q3=filtered[filtered["case_id"]=="Q003"]
        if q3.empty: st.info("No matching Q003 run.")
        else:
            last=q3.iloc[-1]
            stages={f"Agent {i}":last.get(f"agent{i}_seconds") for i in range(5)}
            stage_frame=pd.DataFrame([{"Agent":k,"Seconds":v} for k,v in stages.items() if pd.notna(v)])
            if stage_frame.empty: st.info("Per-agent timing: N/A")
            else: st.bar_chart(stage_frame.set_index("Agent"),y_label="seconds")
    st.markdown("### Query-wise saved runs")
    columns=["experiment_id","run_id","case_id","query","workflow","mode","final_status","scientific_verdict","administrative_decision","technical_failure","evidence_records","agent1_model_calls","agent1_invalid_actions","agent1_fallback","total_seconds","traceable_records","evidence_ids","claim_ids","verification_status"]
    shown=filtered[columns].copy()
    shown["total_seconds"]=shown["total_seconds"].map(lambda x: "N/A" if pd.isna(x) else f"{x:.3f} s")
    st.dataframe(shown,hide_index=True,width="stretch")
    st.markdown("### Metric availability")
    st.caption("Operational durations, evidence counts and action counts are recorded observations. Accuracy, scientific precision/recall/F1, retrieval relevance metrics, citation entailment, RAM and VRAM are NOT_EVALUABLE where reference labels or measurements are absent.")
    try:
        comparison_path=Path(__file__).resolve().parents[1]/"FINAL_SUBMISSION"/"01_RESULTS"/"model_comparison.csv"
        comparison=pd.read_csv(comparison_path)
        st.markdown("### Baseline and COSIN configuration availability · all exported runs")
        st.dataframe(comparison,hide_index=True,width="stretch")
    except (OSError,ValueError,KeyError):
        st.info("Model comparison: N/A; no saved comparison table is available.")
    st.markdown("### Failure and resource summary")
    tech_available=filtered["technical_failure"].dropna()
    if tech_available.empty: st.caption("Technical failure rate: N/A")
    else: st.caption(f"Technical failures: {int((tech_available == True).sum())} / {len(tech_available)} runs with a recorded flag.")
    st.caption("Historical process RAM, GPU VRAM and CPU utilization were not recorded: N/A.")
    st.download_button("Download displayed runs as CSV", shown.to_csv(index=False).encode("utf-8-sig"), "cosin_historical_runs.csv", "text/csv")
