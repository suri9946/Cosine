"""COSIN Final Scientific Research Report Component.

Supports both:
- Workflow A (Research Assistant): Fast compound lookup with structure card & DailyMed status.
- Workflow B (Research Investigation): Full 9-section report with verbatim hypothesis,
  claim-level verdicts, transparent EVS/ARS scores, and provenance.
"""

from __future__ import annotations

from typing import Any
import streamlit as st
from ui.structure_view import render_compound_card
from ui.theme import render_status_pill


def _val(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _verdict_badge_html(verdict: str) -> str:
    colors = {
        "SUPPORTED": ("#1E6F50", "#E6F4EA"),
        "CONTRADICTED": ("#A61B1B", "#FDE8E8"),
        "MIXED": ("#9C5700", "#FEF3C7"),
        "INSUFFICIENT_EVIDENCE": ("#4A5568", "#EDF2F7"),
        "NOT_EVALUABLE": ("#3B4A6B", "#EBF4FF"),
    }
    fg, bg = colors.get(verdict, ("#4A5568", "#EDF2F7"))
    return (
        f'<span style="background-color:{bg};color:{fg};padding:0.15rem 0.5rem;'
        f'border-radius:4px;font-size:0.75rem;font-weight:600;">{verdict}</span>'
    )


def render_scientific_report(result: Any) -> None:
    """Render the structured scientific research report for Workflow A or Workflow B."""
    status = str(_val(result, "status", "UNKNOWN"))
    answer = str(_val(result, "answer", "") or "").strip()
    question = str(_val(result, "question", ""))
    workflow = str(_val(result, "workflow", "B"))
    compound_name = str(_val(result, "compound_name", "") or "Unresolved")
    compound_formula = _val(result, "compound_formula") or "N/A"
    compound_mw = _val(result, "compound_mw")
    intent_type = _val(result, "intent_type") or "N/A"
    router_result = _val(result, "router_result") or {}
    source_status = _val(result, "source_status") or {}
    timings = _val(result, "stage_timings_ms", {}) or {}
    total_ms = timings.get("total")
    total_time_str = f"{total_ms / 1000:.2f}s" if total_ms else "N/A"
    mw_text = f"{compound_mw:.2f} g/mol" if isinstance(compound_mw, (int, float)) else (str(compound_mw) if compound_mw else "N/A")

    # Surface unavailable / failed source adapters transparently
    unavailable_sources = [k for k, v in source_status.items() if v in {"UNAVAILABLE", "ERROR"}]
    if unavailable_sources:
        st.info(
            "Source availability notice: "
            + ", ".join(f"{src.upper()} ({source_status[src]})" for src in unavailable_sources)
            + "."
        )

    # Surface ambiguity notice if Agent 0 flagged the query
    if isinstance(router_result, dict) and router_result.get("is_ambiguous"):
        st.warning(
            f"Routing Ambiguity Notice: {router_result.get('ambiguity_reason') or 'Ambiguous query'} "
            f"— conservatively routed to Workflow {workflow}."
        )

    # =========================================================================
    # WORKFLOW A — RESEARCH ASSISTANT FAST LOOKUP
    # =========================================================================
    if workflow == "A":
        st.markdown(
            f"""
            <div class="cosin-plain-summary">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                    <span style="font-size: 0.8125rem; font-weight: 700; color: #14746F; letter-spacing: 0.05em; text-transform: uppercase;">
                        RESEARCH ASSISTANT — FACTUAL COMPOUND LOOKUP
                    </span>
                    <div>{render_status_pill(status)}</div>
                </div>
                <div style="font-size: 0.925rem; color: #2D3748; line-height: 1.6;">
                    <strong>Original Query:</strong> "{question}"<br/>
                    <strong>Workflow:</strong> A (Direct API Lookup, no LLM inference) &nbsp;|&nbsp;
                    <strong>Completed in:</strong> {total_time_str}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Compound Identity & 2D Structure")
        render_compound_card(result)

        st.markdown("#### Retrieved Factual Summary & Product Label Status")
        if answer:
            st.markdown(answer)
        else:
            st.warning("No factual compound or product label records were retrieved for this query.")

        st.caption(
            "This is a factual lookup (Workflow A). For scientific hypothesis or formulation verification, "
            "rephrase your query as a specific testable claim."
        )
        return

    # =========================================================================
    # WORKFLOW B — RESEARCH INVESTIGATION
    # =========================================================================
    evs = _val(result, "evidence_validation_score")
    ars = _val(result, "answer_relevance_score")

    st.markdown(
        f"""
        <div class="cosin-plain-summary">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                <span style="font-size: 0.8125rem; font-weight: 700; color: #14746F; letter-spacing: 0.05em; text-transform: uppercase;">
                    RESEARCH INVESTIGATION — EXECUTIVE SUMMARY
                </span>
                <div>{render_status_pill(status)}</div>
            </div>
            <div style="font-size: 1.15rem; font-weight: 600; color: #1A202C; margin-bottom: 0.75rem; line-height: 1.4;">
                {answer if answer else "No verified conclusion could be reached due to insufficient or contradictory evidence."}
            </div>
            <div style="font-size: 0.9rem; color: #4A5568; line-height: 1.6;">
                <strong>Original Researcher Hypothesis / Query:</strong> "{question}"<br/>
                <strong>Analysis Status:</strong> Evaluated across COSIN routing and 4 scientific stages in <strong>{total_time_str}</strong>.
            </div>
            <div class="cosin-fact-grid">
                <div class="cosin-fact-item">
                    <div class="cosin-fact-label">Detected Compound</div>
                    <div class="cosin-fact-val" style="text-transform:capitalize;">{compound_name}</div>
                </div>
                <div class="cosin-fact-item">
                    <div class="cosin-fact-label">Formula & Weight</div>
                    <div class="cosin-fact-val">{compound_formula} ({mw_text})</div>
                </div>
                <div class="cosin-fact-item">
                    <div class="cosin-fact-label">Detected Intent</div>
                    <div class="cosin-fact-val">{intent_type}</div>
                </div>
                <div class="cosin-fact-item">
                    <div class="cosin-fact-label">Safety Standard</div>
                    <div class="cosin-fact-val">Fail-Closed Verification</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if evs is not None or ars is not None:
        sc1, sc2 = st.columns(2)
        with sc1:
            st.metric("Evidence Validation Score (EVS)", f"{evs if evs is not None else 0} / 100")
        with sc2:
            st.metric("Answer Relevance Score (ARS)", f"{ars if ars is not None else 0} / 100")
        st.caption(
            "These scores indicate operational evidence quality and query relevance, "
            "not the clinical truth or probability of the claim. Contradictory evidence always overrides high scores."
        )

    st.markdown("#### 1. Compound Identity & Structure")
    render_compound_card(result)

    st.markdown("#### 2. Original Researcher Hypothesis & Routing")
    st.markdown(f"**Verbatim Hypothesis / Question:** `{question}`")
    if isinstance(router_result, dict) and router_result.get("routing_rationale"):
        st.caption(f"Routing Rationale: {router_result['routing_rationale']}")

    claims = _val(_val(result, "interpretation"), "claims", []) or []
    evidence_list = _val(result, "evidence", []) or []
    verification = _val(result, "verification")
    judgment = _val(result, "judgment")

    st.markdown("---")
    st.markdown("### Formal Scientific Research Report")

    # 3. Established Findings & Proposed Mechanisms
    st.markdown("#### 3. Formulated Claims & Evidence Binding")
    if claims:
        for c in claims:
            cid = _val(c, "claim_id", "")
            ctype = _val(c, "claim_type", "finding")
            txt = _val(c, "text", "")
            refs = _val(c, "evidence_ids", []) or []
            ref_badges = "".join([f'<span class="citation-tag">SRC-{str(r)[:8]}</span>' for r in refs])
            st.markdown(
                f"""
                <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 6px; padding: 0.75rem 1rem; margin-bottom: 0.5rem;">
                    <div style="font-size: 0.925rem; color: #1A202C;">{txt}</div>
                    <div style="margin-top: 0.35rem; font-size: 0.75rem; color: #5A6A80;">
                        Claim ID: <code>{cid}</code> ({ctype}) &nbsp; {ref_badges}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown("*No formulated claims available.*")

    # 4. Supporting Evidence
    st.markdown("#### 4. Retrieved Multi-Source Evidence")
    if evidence_list:
        for idx, ev in enumerate(evidence_list, 1):
            eid = str(_val(ev, "evidence_id", "N/A"))
            src = _val(ev, "source_title") or _val(ev, "source", "Unknown Source")
            prov = str(_val(ev, "provider", "source")).upper()
            url = _val(ev, "source_url", "")
            text = _val(ev, "text") or _val(ev, "content", "")
            score = _val(ev, "relevance_score") or 0.0
            link_str = f'<a href="{url}" target="_blank" style="color: #14746F; text-decoration: none;">[View Source ↗]</a>' if url else ""
            with st.expander(f"Evidence #{idx} [{prov}]: {src}", expanded=(idx == 1)):
                st.markdown(f"**Relevance:** `{score:.4f}` | **Record ID:** `{eid}` {link_str}", unsafe_allow_html=True)
                st.markdown(f"> {text}")
    else:
        st.markdown("*No external source records retrieved.*")

    # 5. Claim-Level Verdicts, EVS/ARS & Quality Review
    st.markdown("#### 5. Claim-Level Verdicts & Quality Review (Scientific Judge)")
    j_claims = _val(judgment, "claims", []) or []
    if j_claims:
        for jc in j_claims:
            cid = _val(jc, "claim_id", "")
            dec = _val(jc, "decision", "UNKNOWN")
            verdict = _val(jc, "claim_verdict", "INSUFFICIENT_EVIDENCE")
            c_evs = _val(jc, "evidence_validation_score", 0)
            c_ars = _val(jc, "answer_relevance_score", 0)
            rat = _val(jc, "rationale", "")
            st.markdown(
                f"""
                <div style="background-color:#FFFFFF;border:1px solid #E2E8F0;border-left:4px solid #14746F;border-radius:6px;padding:0.75rem 1rem;margin-bottom:0.6rem;">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;">
                        <span><strong>Claim {cid}</strong> &nbsp; {_verdict_badge_html(verdict)} &nbsp; <code>{dec}</code></span>
                        <span style="font-size:0.8rem;color:#4A5568;">EVS: <strong>{c_evs}/100</strong> &nbsp;|&nbsp; ARS: <strong>{c_ars}/100</strong></span>
                    </div>
                    <div style="font-size:0.875rem;color:#2D3748;">{rat}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown("*Stage 4 claim-level evaluation was not performed or failed closed.*")

    # 6. Uncertainties, Safeguards & Limitations
    st.markdown("#### 6. Uncertainties, Safeguards & Limitations")
    uncertainty_items = []
    for jc in j_claims:
        for w in _val(jc, "warnings", []) or []:
            uncertainty_items.append(f"- **{_val(jc, 'claim_id')}:** {w}")
    for w in _val(_val(result, "interpretation"), "warnings", []) or []:
        uncertainty_items.append(f"- {w}")
    for w in _val(verification, "warnings", []) or []:
        uncertainty_items.append(f"- {w}")
    for r in _val(judgment, "reasons", []) or []:
        uncertainty_items.append(f"- {r}")
    if uncertainty_items:
        st.markdown("\n".join(uncertainty_items))
    else:
        st.markdown("- Model decisions and retrieval outputs are research aids; they do not establish clinical accuracy or medical safety.")

    # 7. External Literature References
    st.markdown("#### 7. External Literature Verification References")
    ext_claims = _val(verification, "claims", []) or []
    has_refs = False
    for ec in ext_claims:
        for rec in (_val(ec, "records", []) or []):
            has_refs = True
            title = _val(rec, "title", "Untitled Literature Candidate")
            prov = _val(rec, "provider", "Scientific Database")
            url = _val(rec, "source_url", "")
            pmid = _val(rec, "pmid", "")
            doi = _val(rec, "doi", "")
            year = _val(rec, "year", "")
            meta_parts = [prov]
            if year:
                meta_parts.append(str(year))
            if pmid:
                meta_parts.append(f"PMID: <a href='https://pubmed.ncbi.nlm.nih.gov/{pmid}/' target='_blank'>{pmid}</a>")
            if doi:
                meta_parts.append(f"DOI: <a href='https://doi.org/{doi}' target='_blank'>{doi}</a>")
            link_html = f"<a href='{url}' target='_blank' style='color:#14746F;'>[Direct Link ↗]</a>" if url else ""
            st.markdown(
                f"""
                <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 6px; padding: 0.65rem 0.9rem; margin-bottom: 0.5rem;">
                    <div style="font-weight: 500; font-size: 0.9rem; color: #1A202C;">{title}</div>
                    <div style="font-size: 0.775rem; color: #5A6A80; margin-top: 0.25rem;">
                        {' • '.join(meta_parts)} &nbsp; {link_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    if not has_refs:
        st.markdown("*No external literature records retrieved or external verification was partial/unavailable.*")
