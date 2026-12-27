"""Audience-friendly view over genuine saved run audits."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
EVAL=ROOT/"data"/"processed"/"evaluations"


def _saved_cases() -> list[dict[str,Any]]:
    items=[]
    for folder in sorted(EVAL.glob("cosin-research-benchmark-v1_*")):
        p=folder/"predictions.json"
        if not p.exists(): continue
        try: data=json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError,json.JSONDecodeError): continue
        rows=data if isinstance(data,list) else data.get("predictions",[])
        for row in rows:
            if row.get("case_id") not in {"Q001","Q003"}: continue
            audit_path=Path(str(row.get("audit_path") or ""))
            if not audit_path.is_absolute(): audit_path=ROOT/audit_path
            if not audit_path.exists(): continue
            try: audit=json.loads(audit_path.read_text(encoding="utf-8-sig"))
            except (OSError,json.JSONDecodeError): continue
            items.append({"label":f"{row.get('case_id')} · {folder.name} · {row.get('run_id')}","prediction":row,"audit":audit,"folder":folder.name})
    return items


def render_saved_replay() -> None:
    st.markdown("## Saved Experiment Replay")
    st.info("Historical replay: the original recorded data below are not a fresh live execution. No model or provider calls are made.")
    items=_saved_cases()
    if not items:
        st.warning("No readable saved Q001/Q003 audits were found. Other application pages remain available.")
        return
    ids=[x["label"] for x in reversed(items)]
    chosen=st.selectbox("Select a saved execution",ids)
    item=next(x for x in items if x["label"]==chosen)
    pred,audit=item["prediction"],item["audit"]
    st.session_state["replay_run"] = audit
    st.caption(f"Saved experiment: {item['folder']} · Run ID: `{pred.get('run_id','N/A')}`")
    st.markdown(f"### {pred.get('query',audit.get('question','Question unavailable'))}")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Workflow",pred.get("workflow","N/A"));c2.metric("Final status",pred.get("final_status","N/A"));c3.metric("Scientific verdict",pred.get("scientific_verdict") or "N/A");c4.metric("Duration",f"{(pred.get('stage_timings_ms') or {}).get('total',0)/1000:.3f} s")
    router=audit.get("router_result") or {}
    st.markdown("### Routing and agent progression")
    st.write(f"Intent: **{router.get('intent_type',audit.get('intent_type','N/A'))}** · Workflow **{pred.get('workflow','N/A')}**")
    path=audit.get("execution_path") or []
    if path: st.dataframe(path,hide_index=True,use_container_width=True)
    else: st.caption("Agent progression: N/A")
    st.markdown("### Evidence and interpretation")
    evidence=audit.get("evidence") or []
    st.write(f"Retrieved record count: **{len(evidence)}**")
    if pred.get("case_id")=="Q001":
        st.write("Structured source formula", audit.get("compound_formula") or "Unavailable")
    claims=(audit.get("interpretation") or {}).get("claims") or []
    if claims:
        st.dataframe([{ "Claim ID":x.get("claim_id","N/A"),"Text":x.get("text",""),"Evidence IDs":", ".join(x.get("evidence_ids") or []),"Status":x.get("status","N/A")} for x in claims],hide_index=True,use_container_width=True)
    else:
        st.write((audit.get("interpretation") or {}).get("answer") or "No accepted scientific claims were recorded.")
    refs=[]
    for source in evidence:
        if not isinstance(source,dict):continue
        refs.append({"Evidence ID":source.get("evidence_id") or source.get("record_id") or "N/A","Provider":source.get("provider","N/A"),"Identifier":source.get("pmid") or source.get("pmcid") or source.get("doi") or source.get("pubchem_cid") or "N/A","Title":source.get("title") or source.get("source_title") or "N/A","URL":source.get("source_url") or "N/A"})
    if refs: st.dataframe(refs,hide_index=True,use_container_width=True)
    ver=audit.get("verification") or {};st.write(f"Verification status: **{ver.get('status','N/A')}**")
    st.write(f"Administrative decision: **{pred.get('administrative_decision') or 'N/A'}** · Answer approved: **{pred.get('actual_answer_approved') if pred.get('actual_answer_approved') is not None else 'N/A'}** · Abstained: **{pred.get('abstained') if pred.get('abstained') is not None else 'N/A'}**")
    if pred.get("technical_execution_failure"): st.warning("This saved run recorded a technical execution failure. Inspect the audit details before interpreting it.")
    st.markdown("### Technical details")
    with st.expander("Provider statuses, stage durations and failure details"):
        st.json({"source_status":audit.get("source_status"),"stage_timings_ms":audit.get("stage_timings_ms"),"stage_errors":audit.get("stage_errors"),"agent1_model":(audit.get("evidence_package") or {}).get("agent1_model"),"agent2_diagnostics":((audit.get("interpretation") or {}).get("raw_response") or {}).get("agent2_generation_diagnostics")})
