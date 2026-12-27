"""COSIN Dynamic Scientific Sources & Provenance Viewer.

Displays normalized SourceRecord items and per-adapter status from the active
or selected ResearchRun, with provider filtering and provenance metadata.
"""

from __future__ import annotations

from typing import Any
import streamlit as st


def _val(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def render_sources_page(current_run: Any = None) -> None:
    """Render dynamic SourceRecord items and adapter status for the active run."""
    st.markdown("### Scientific Sources & Provenance")
    if current_run:
        st.caption(f"Recorded sources · {_val(current_run, 'request_id', 'ID unavailable')}")
        st.write(_val(current_run, "question", "Question unavailable"))

    if not current_run:
        st.info("No active research run selected. Submit a query in **New Research** or open a run from **Research History** to inspect its retrieved sources.")
        return

    source_status = _val(current_run, "source_status", {}) or {}
    if source_status:
        st.markdown("#### Adapter Status")
        cols = st.columns(len(source_status))
        for col, (provider, status) in zip(cols, source_status.items()):
            with col:
                st.metric(label=provider.upper(), value=status)

    records = _val(current_run, "source_records", []) or _val(current_run, "evidence", []) or []
    if not records:
        st.warning("No SourceRecord items were retrieved for this query.")
        return

    providers = sorted({str(_val(r, "provider", "unknown")) for r in records})
    selected_provider = st.selectbox("Filter by provider:", options=["All"] + providers, index=0)

    filtered = records if selected_provider == "All" else [
        r for r in records if str(_val(r, "provider", "")) == selected_provider
    ]
    st.markdown(f"**Showing {len(filtered)} of {len(records)} SourceRecord(s)**")

    for idx, rec in enumerate(filtered, 1):
        provider = str(_val(rec, "provider", "unknown")).upper()
        title = _val(rec, "title") or _val(rec, "source_title") or _val(rec, "source") or "Untitled Record"
        url = _val(rec, "source_url", "")
        content = _val(rec, "content") or _val(rec, "text") or ""
        content_hash = _val(rec, "content_hash", "")
        retrieved_at = _val(rec, "retrieved_at", "")
        score = _val(rec, "relevance_score", 0.0)
        relevance = _val(rec, "relevance_category", "UNCLASSIFIED")

        with st.expander(f"{idx}. [{provider}] {title}", expanded=(idx == 1)):
            if url:
                st.markdown(f"**Source URL:** [{url}]({url})")
            st.markdown(f"**Relevance:** `{relevance}` | **Relevance Score:** `{score}` | **Retrieved At:** `{retrieved_at or 'N/A'}`")
            if content_hash:
                st.markdown(f"**SHA-256 Content Hash:** `{content_hash}`")
            st.markdown(f"> {content}")
