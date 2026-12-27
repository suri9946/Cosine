"""Interactive Source-Backed Knowledge Graph Viewer for COSIN v3.0."""

from __future__ import annotations

from typing import Any
import streamlit as st

_EDGE_STYLES = {
    "direct_experimental": ("#1E6F50", "Direct Experimental"),
    "indirect_mechanistic": ("#14746F", "Indirect Mechanistic"),
    "computational": ("#2B6CB0", "Computational"),
    "curated_structural": ("#805AD5", "Curated structural relationship"),
    "contradictory": ("#A61B1B", "Contradictory"),
    "unverified": ("#718096", "Unverified / Mention"),
}


def _val(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def render_knowledge_graph_panel(run: Any) -> None:
    """Render the NetworkX Knowledge Graph relationships with mandatory source inspection."""
    st.markdown("### Knowledge Graph Investigation & Provenance")
    st.caption(
        "Source-backed biological and chemical relationships. Paper co-occurrence is never treated as a confirmed causal interaction."
    )

    graph_data = _val(run, "graph_data") or {}
    nodes = graph_data.get("nodes") or []
    edges = graph_data.get("edges") or []
    package = _val(run, "evidence_package")
    if package is not None:
        edges = [e for e in (_val(package, "graph_edges") or []) if isinstance(e, dict)]
        nodes = {e.get(key) for e in edges for key in ("subject", "object")}

    if not nodes or not edges:
        st.info("No graph relationships were recorded in this run’s evidence package.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Graph Nodes", len(nodes))
    with c2:
        st.metric("Provenance Edges", len(edges))
    with c3:
        ev_pkg = _val(run, "evidence_package") or {}
        cov = _val(ev_pkg, "coverage") or {}
        kg_trig = _val(cov, "graph_fallback_triggered", False)
        st.metric("KG Fallback Triggered", "Yes" if kg_trig else "No")

    # Visual legend
    legend_html = " ".join(
        f'<span style="display:inline-block;margin-right:0.75rem;font-size:0.78rem;">'
        f'<span style="display:inline-block;width:10px;height:10px;background:{color};border-radius:2px;margin-right:4px;"></span>{label}</span>'
        for color, label in _EDGE_STYLES.values()
    )
    st.markdown(legend_html, unsafe_allow_html=True)

    ev_types = sorted({str(e.get("evidence_type", "unverified")) for e in edges})
    chosen_type = st.selectbox("Filter relationships by evidence type:", options=["All"] + ev_types, index=0)
    filtered = edges if chosen_type == "All" else [e for e in edges if e.get("evidence_type") == chosen_type]

    if not filtered:
        st.warning("No relationships match the selected evidence type.")
        return

    labels = [
        f"{i+1}. {e.get('subject')} --[{e.get('relation')}]--> {e.get('object')} ({e.get('evidence_type', 'unverified')})"
        for i, e in enumerate(filtered)
    ]
    selected_idx = st.selectbox("Select a relationship to inspect its source provenance:", options=range(len(filtered)), format_func=lambda idx: labels[idx])
    edge = filtered[selected_idx]
    color, type_label = _EDGE_STYLES.get(str(edge.get("evidence_type", "unverified")), ("#718096", "Unverified"))

    st.markdown(
        f"""
        <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-left:4px solid {color};border-radius:6px;padding:0.9rem 1rem;margin-top:0.5rem;">
            <div style="font-weight:600;color:#1A202C;">{edge.get('subject')} ({edge.get('subject_type')}) &rarr; <code>{edge.get('relation')}</code> &rarr; {edge.get('object')} ({edge.get('object_type')})</div>
            <div style="font-size:0.825rem;color:#4A5568;margin-top:0.4rem;">
                <strong>Evidence Type:</strong> {type_label} &nbsp;|&nbsp;
                <strong>Verification:</strong> <code>{edge.get('verification_status', 'unverified')}</code> &nbsp;|&nbsp;
                <strong>Model:</strong> {edge.get('experimental_model', 'Not specified')} &nbsp;|&nbsp;
                <strong>Species:</strong> {edge.get('species', 'Not specified')}
            </div>
            <div style="font-size:0.825rem;color:#2D3748;margin-top:0.4rem;">
                <strong>Source ID:</strong> <code>{edge.get('source_id', 'N/A')}</code> &nbsp;|&nbsp;
                <a href="{edge.get('source_url', '#')}" target="_blank" style="color:#14746F;">[Open Original Source ↗]</a>
            </div>
            <div style="font-size:0.825rem;color:#4A5568;margin-top:0.4rem;font-style:italic;">
                "{edge.get('evidence_passage', 'No excerpt recorded.')}"
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
