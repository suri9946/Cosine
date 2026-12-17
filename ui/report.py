"""COSIN Final Scientific Research Report Component (v3.0).

Supports:
- Workflow A (Research Assistant): Compound identity (with InChIKey & 2D structure),
  multi-compound comparison, toxicity context table, DailyMed status, and references.
- Workflow B (Research Investigation): 17-section Scientific Investigation Report
  with verbatim hypothesis, KG fallback paths, Agent 2 summary, Agent 3 verification,
  claim-level verdicts, and EVS/ARS with status distinction.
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
    if not tox_list:
        st.caption("No regulatory or toxicity context was retrieved.")
        return
    st.caption("Regulatory and hazard findings are shown as source context; they are not experimental comparisons.")
    rows = [
        {
            "Context": t.get("context_type", "REGULATORY_HAZARD"),
            "Compound": t.get("compound_name", ""),
            "Finding": t.get("finding", ""),
            "Source": t.get("source_id", ""),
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


def _render_hypothesis_relevance(records: list[Any], direct_evidence_found: bool) -> None:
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
        content = str(_val(record, "content", "") or _val(record, "text", ""))
        rows.append({
            "Source record": title,
            "Relevance to hypothesis": _classify_hypothesis_relevance(record),
            "Abstract excerpt": content[:320] + ("…" if len(content) > 320 else ""),
        })
    if rows:
        st.markdown("**Relevance classification of retrieved records**")
        st.dataframe(rows, width="stretch", hide_index=True)
    st.caption(
        "Direct hypothesis evidence coverage is tracked independently: "
        f"{'found' if direct_evidence_found else 'not found'}. Related literature does not increase this metric."
    )


def _render_query_compound_structures(evidence_package: Any) -> None:
    compound_map = _val(evidence_package, "compounds", {}) or {}
    if not compound_map:
        return
    st.markdown("#### Query Compounds: Verified 2D Structures")
    for name, bundle in compound_map.items():
        data = (bundle or {}).get("pubchem") or {}
        if data.get("found"):
            render_compound_card({"compound_name": name}, compound_data=data)
        else:
            st.caption(f"{name}: a verified PubChem structure was not resolved for this run.")


def _render_related_study_structures(evidence_package: Any) -> None:
    links = _val(evidence_package, "study_compounds", []) or []
    related = _val(evidence_package, "related_studies", []) or []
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
    status = str(_val(result, "status", "UNKNOWN"))
    answer = str(_val(result, "answer", "") or "").strip()
    question = str(_val(result, "question", ""))
    workflow = str(_val(result, "workflow", "B"))
    compound_name = str(_val(result, "compound_name", "") or "Unresolved")
    compounds = _val(result, "compounds", []) or ([compound_name] if compound_name != "Unresolved" else [])
    compound_formula = _val(result, "compound_formula") or "N/A"
    compound_mw = _val(result, "compound_mw")
    intent_type = _val(result, "intent_type") or "N/A"
    router_result = _val(result, "router_result") or {}
    source_status = _val(result, "source_status") or {}
    ev_pkg = _val(result, "evidence_package") or {}
    tox_contexts = _val(result, "toxicity_contexts") or _val(ev_pkg, "toxicity_contexts", []) or []
    timings = _val(result, "stage_timings_ms", {}) or {}
    total_ms = timings.get("total")
    total_time_str = f"{total_ms / 1000:.2f}s" if total_ms else "N/A"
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
    provider_timings = _val(result, "provider_timings", []) or []
    if provider_timings:
        st.markdown("#### Agent 1 Provider Timings")
        st.caption("Measured sequential adapter calls; elapsed time includes the adapter's network requests and response parsing.")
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
    package = _val(result, "evidence_package", None)
    if isinstance(package, dict) and package.get("tool_call_history"):
        with st.expander("Agent 1 retrieval trace (ChemLLM tool calls)", expanded=False):
            mode = package.get("retrieval_mode")
            model_info = package.get("agent1_model") or {}
            st.caption(f"Mode {mode} · model {model_info.get('configured_model')} · sufficiency decided by "
                       f"{model_info.get('sufficiency_decided_by', 'python')}")
            st.dataframe([
                {"#": c.get("sequence"), "Tool": c.get("tool"), "Status": c.get("status"),
                 "Provider": c.get("provider_status"), "Records": len(c.get("record_ids") or []),
                 "Query / target": str((c.get("arguments") or {}).get("query") or (c.get("arguments") or {}).get("compound") or "")[:120],
                 "By": c.get("initiated_by")}
                for c in package["tool_call_history"]
            ], width="stretch", hide_index=True)
            if package.get("missing_evidence"):
                st.markdown("**Missing evidence (deterministic):**\n" + "\n".join(f"- {g}" for g in package["missing_evidence"]))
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
                    <strong>Original Question:</strong> "{question}"<br/>
                    <strong>Detected Compound(s):</strong> {', '.join(compounds) if compounds else compound_name} &nbsp;|&nbsp;
                    <strong>Completed in:</strong> {total_time_str} (No LLM calls)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Compound Identity & 2D Structure")
        render_compound_card(result)
        _render_query_compound_structures(ev_pkg)

        # Multi-compound comparison table when 2+ compounds were resolved
        pkg_compounds = _val(ev_pkg, "compounds", {}) or {}
        if len(pkg_compounds) >= 2:
            st.markdown("#### Multi-Compound Property Comparison")
            comp_rows = []
            for cname, cbundle in pkg_compounds.items():
                pc = (cbundle or {}).get("pubchem") or {}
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

        st.markdown("#### Pharmacology, Regulatory Status & Summary")
        if answer:
            st.markdown(answer)
        else:
            st.warning("No factual compound or product label records were retrieved for this query.")

        st.markdown("#### Toxicity & Safety Context")
        _render_toxicity_table(tox_contexts)

        st.markdown("#### Direct Source References")
        records = _val(result, "source_records") or _val(result, "evidence") or []
        for idx, rec in enumerate(records, 1):
            url = _val(rec, "source_url", "")
            title = _val(rec, "title") or _val(rec, "source_title") or "Source Record"
            prov = str(_val(rec, "provider", "")).upper()
            ts = _val(rec, "retrieved_at", "")
            st.markdown(f"{idx}. **[{prov}]** [{title}]({url}) *(retrieved: {ts or 'N/A'})*")
        return

    # =========================================================================
    # WORKFLOW B — 17-SECTION RESEARCH INVESTIGATION REPORT
    # =========================================================================
    evs = _val(result, "evidence_validation_score")
    ars = _val(result, "answer_relevance_score")
    relevance_score = _val(result, "relevance_score")
    decision_score = _val(result, "decision_score")
    claims = _val(_val(result, "interpretation"), "claims", []) or []
    summary_12 = _val(_val(result, "interpretation"), "structured_summary", {}) or {}
    evidence_list = _val(result, "evidence", []) or []
    verification = _val(result, "verification")
    judgment = _val(result, "judgment")
    cov = _val(ev_pkg, "coverage", {}) or {}
    graph_paths = _val(ev_pkg, "graph_paths", []) or []
    graph_edges = _val(ev_pkg, "graph_edges", []) or []

    st.markdown(
        f"""
        <div class="cosin-plain-summary">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                <span style="font-size: 0.8125rem; font-weight: 700; color: #14746F; letter-spacing: 0.05em; text-transform: uppercase;">
                    WORKFLOW B — SCIENTIFIC HYPOTHESIS INVESTIGATION
                </span>
                <div>{render_status_pill(status)}</div>
            </div>
            <div style="font-size: 1.15rem; font-weight: 600; color: #1A202C; margin-bottom: 0.75rem; line-height: 1.4;">
                {answer if answer else "No verified conclusion could be reached due to insufficient or contradictory evidence."}
            </div>
            <div class="cosin-fact-grid">
                <div class="cosin-fact-item">
                    <div class="cosin-fact-label">Compound(s)</div>
                    <div class="cosin-fact-val" style="text-transform:capitalize;">{', '.join(compounds) if compounds else compound_name}</div>
                </div>
                <div class="cosin-fact-item">
                    <div class="cosin-fact-label">Primary Formula & Weight</div>
                    <div class="cosin-fact-val">{compound_formula} ({mw_text})</div>
                </div>
                <div class="cosin-fact-item">
                    <div class="cosin-fact-label">Intent & Duration</div>
                    <div class="cosin-fact-val">{intent_type} ({total_time_str})</div>
                </div>
                <div class="cosin-fact-item">
                    <div class="cosin-fact-label">KG Fallback</div>
                    <div class="cosin-fact-val">{'Triggered' if _val(cov, 'graph_fallback_triggered') else 'Not Needed'}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### 1. Original Researcher Hypothesis")
    st.info(question)

    st.markdown("#### 2. Detected Compounds & Biological Entities")
    render_compound_card(result)
    _render_query_compound_structures(ev_pkg)
    if isinstance(router_result, dict):
        st.markdown(
            f"- **Compounds:** {', '.join(router_result.get('compounds') or [compound_name])}\n"
            f"- **Parent / Modification / Position:** {router_result.get('parent_compound') or 'N/A'} / "
            f"{router_result.get('proposed_modification') or 'None'} / "
            f"{router_result.get('modification_position') or 'N/A'} "
            f"(`{router_result.get('structure_resolution_status', 'resolved')}`)\n"
            f"- **Comparator:** {router_result.get('comparator') or 'N/A'}\n"
            f"- **Proposed Effects / Endpoints:** {', '.join(router_result.get('proposed_effects') or ['None specified'])}\n"
            f"- **Targets / Pathways:** {', '.join(router_result.get('targets_pathways') or ['None explicitly named'])}\n"
            f"- **Excipients:** {', '.join(router_result.get('excipients') or ['None'])}\n"
            f"- **Experimental Context Cues:** {', '.join(router_result.get('experimental_context') or ['None specified'])}"
        )

    st.markdown("#### 3. Retrieval Strategy & Evidence Coverage")
    st.markdown(
        f"- **Adequate coverage:** `{'YES' if _val(cov, 'sufficiency_status') == 'SUFFICIENT' else 'NO'}` | "
        f"**Coverage status:** `{_val(cov, 'sufficiency_status', 'N/A')}` | "
        f"**Direct Evidence Found:** `{_val(cov, 'direct_evidence_found', False)}` | "
        f"**Compounds Covered:** `{', '.join(_val(cov, 'compounds_covered', []) or []) or 'None'}`"
    )
    if _val(cov, "missing_information"):
        st.caption("Evidence Gaps Detected: " + "; ".join(_val(cov, "missing_information", [])))
    ranked_source_records = _val(result, "source_records", []) or evidence_list
    _render_hypothesis_relevance(ranked_source_records, bool(_val(cov, "direct_evidence_found", False)))

    st.markdown("#### 4. Direct Evidence Findings")
    direct_recs = _val(ev_pkg, "direct_studies", []) or [e for e in evidence_list if _val(e, "evidence_tier") == "direct_hypothesis"]
    if direct_recs:
        for r in direct_recs[:5]:
            st.markdown(f"- **[{str(_val(r, 'provider', '')).upper()}]** {_val(r, 'title') or _val(r, 'source_title')} — {_val(r, 'content') or _val(r, 'text', '')[:220]}")
    else:
        st.markdown("*No direct hypothesis-level experimental studies were retrieved.*")
    st.markdown("#### 5. Individual Compound Research Findings")
    indiv_recs = _val(ev_pkg, "individual_compound_studies", []) or [e for e in evidence_list if _val(e, "evidence_tier") == "individual_compound"]
    if indiv_recs:
        for r in indiv_recs[:5]:
            st.markdown(f"- **[{_val(r, 'compound_name', '')}]** {_val(r, 'title') or _val(r, 'source_title')}")
    else:
        st.markdown("*No separate individual-compound studies listed.*")
    _render_related_study_structures(ev_pkg)

    st.markdown("#### 6. Knowledge Graph Investigation & 7. Relevant Graph Relationships")
    if graph_paths or graph_edges:
        for p in graph_paths[:5]:
            st.markdown(f"- **Path:** `{' -> '.join(p)}`")
        st.caption(f"Inspect all {len(graph_edges)} traversed provenance edges in the **Knowledge Graph & Entities** tab.")
    else:
        st.markdown("*Knowledge graph fallback was not triggered or no paths were required.*")
    kg_status = _val(ev_pkg, "kg_fallback_status", "")
    if kg_status:
        st.caption(f"Knowledge graph fallback status: `{kg_status}`")

    st.markdown("#### 8. Agent 2 Scientific Evidence Summary")
    if summary_12:
        summary_text = summary_12.get("summary_text") or ""
        if summary_text:
            st.info(summary_text)
        summary_citations = summary_12.get("summary_citations") or []
        if summary_citations:
            citation_map = "; ".join(f"{item['ref']} = {item['evidence_id']}" for item in summary_citations)
            st.caption(f"Summary citation mapping (Agent 2 reference to stable evidence ID): {citation_map}")
        if summary_12.get("evidence_status") == "INSUFFICIENT_EVIDENCE":
            st.warning("Agent 2 did not turn titles, citation metadata, or unrelated records into scientific findings.")
        summary_entities = summary_12.get("entities_involved") or compounds or [compound_name]
        if isinstance(summary_entities, str):
            summary_entities = [summary_entities]
        st.markdown(
            f"- **Compounds addressed:** {', '.join(summary_entities)}\n"
            f"- **Methods / Models:** {', '.join(summary_12.get('methods_and_models') or ['Not specified'])}\n"
            f"- **Direct vs. Indirect Claims:** {summary_12.get('direct_vs_indirect_evidence', {})}"
        )
        for label, key in (
            ("Observed results", "observed_results"),
            ("Supporting findings", "supporting_findings"),
            ("Contradictory findings", "contradicting_findings"),
            ("Mechanisms discussed", "mechanisms_investigated"),
            ("Evidence limitations", "limitations_and_unresolved"),
        ):
            values = summary_12.get(key) or []
            if values:
                st.markdown(f"**{label}**")
                for value in values:
                    st.markdown(f"- {value}")
        evidence_basis = summary_12.get("evidence_basis") or []
        if evidence_basis:
            if all(item.get("metadata_only") for item in evidence_basis):
                heading = "Available records (metadata only; not used as findings)"
            elif summary_12.get("evidence_status") == "INSUFFICIENT_EVIDENCE":
                heading = "Candidate records reviewed (none used as findings)"
            else:
                heading = "Studies Agent 2 used"
            st.markdown(f"**{heading}**")
            for item in evidence_basis:
                title = item.get("title") or "Source record"
                url = item.get("source_url") or ""
                evidence_id = item.get("evidence_id") or "ID unavailable"
                compound = item.get("compound_name") or "compound not tagged"
                source = f"[{title}]({url})" if url else title
                st.markdown(f"- `{compound}` · `{evidence_id}` · {source} ({item.get('provider', 'unknown')})")
                if item.get("excerpt"):
                    st.caption(item["excerpt"])
    if claims:
        for c in claims:
            refs = ", ".join(_val(c, "evidence_ids", []) or []) or "No evidence IDs"
            st.markdown(f"- **[{_val(c, 'claim_id')}] ({_val(c, 'evidence_directness', 'unknown')})** {_val(c, 'text')}  \n  Evidence: `{refs}`")
    else:
        st.markdown("*No Agent 2 claims formulated.*")

    st.markdown("#### 9. Agent 3 Independent Literature Verification")
    hypothesis_path = _val(verification, "original_hypothesis_search")
    claim_paths = _val(verification, "claim_searches", []) or []
    counter_paths = _val(verification, "counter_evidence_searches", []) or []
    for label, path_items in (
        ("Original hypothesis search", [hypothesis_path] if hypothesis_path else []),
        ("Per-claim independent searches", claim_paths),
        ("Counter-evidence searches", counter_paths),
    ):
        st.markdown(f"**{label}**")
        if not path_items:
            st.caption("Not run or unavailable in this historical record.")
        for path in path_items:
            st.markdown(
                f"- `{_val(path, 'path_type', label)}` · claim `{_val(path, 'claim_id', 'hypothesis')}` · "
                f"status `{_val(path, 'status', 'UNKNOWN')}` · attempts `{_val(path, 'attempt_count', 0)}` · "
                f"records `{len(_val(path, 'records', []) or [])}` · evidence IDs: "
                f"`{', '.join(_val(path, 'evidence_ids', []) or []) or 'none'}`"
            )
            if _val(path, "query_history", []):
                st.caption("Queries: " + " | ".join(_val(path, "query_history", [])))
    ext_claims = _val(verification, "claims", []) or []
    claim_path_status = _val(verification, "claim_path_status", "")
    if ext_claims:
        for ec in ext_claims:
            claim_evidence_ids = _val(ec, "evidence_ids", []) or [
                _val(record, "evidence_id", "") for record in (_val(ec, "records", []) or [])
                if _val(record, "evidence_id", "")
            ]
            st.markdown(
                f"- **Claim {_val(ec, 'claim_id')}:** `{_val(ec, 'status')}` "
                f"(Attempts: {_val(ec, 'attempt_count', 1)}, Records: {len(_val(ec, 'records', []) or [])}, "
                f"Supporting: {len(_val(ec, 'supporting_records', []) or [])}, Contradicting: {len(_val(ec, 'contradicting_records', []) or [])}; "
                f"Evidence IDs: `{', '.join(claim_evidence_ids) or 'none'}`)"
            )
    elif claim_path_status == "SKIPPED_AGENT2_FAILURE":
        independent_paths = ([hypothesis_path] if hypothesis_path else []) + list(counter_paths)
        independent_complete = bool(independent_paths) and all(
            str(_val(path, "status", "UNAVAILABLE")).upper() in {"RECORDS_FOUND", "NO_RECORDS"}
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

    st.markdown("#### 10. Supporting Evidence & 11. Contradictory Evidence")
    supp_f = _val(ev_pkg, "supporting_findings", []) or []
    contr_f = _val(ev_pkg, "contradicting_findings", []) or []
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
    _render_experimental_comparisons()
    st.markdown("#### Regulatory & Toxicity Context")
    _render_toxicity_table(tox_contexts)

    st.markdown("#### 13. Claim-Level Verdicts & 14. Relevance / Decision Scores")
    scientific_verdict = _val(result, "scientific_verdict") or _val(judgment, "scientific_verdict", "NOT_EVALUABLE")
    administrative_decision = _val(result, "administrative_decision") or _val(judgment, "administrative_decision", status)
    st.markdown(f"- **Scientific verdict:** `{scientific_verdict}` | **Administrative decision:** `{administrative_decision}`")
    score1, score2 = st.columns(2)
    with score1:
        rs_state = _val(result, "relevance_score_status") or _val(_val(result, "score_breakdown", {}) or {}, "relevance_score", {}).get("status", "NOT_EVALUABLE")
        st.metric("Relevance Score (RS)", f"{relevance_score} / 100" if relevance_score is not None else rs_state)
    with score2:
        ds_state = _val(result, "decision_score_status") or _val(_val(result, "score_breakdown", {}) or {}, "decision_score", {}).get("status", "NOT_EVALUABLE")
        st.metric("Decision Score (DS)", f"{decision_score} / 100" if decision_score is not None else ds_state)
    st.caption("RS is the deterministic weighted evidence-alignment rubric. DS scores resolved claim outcomes only: supported = 1, partially supported = 0.5, contradicted = 0. MIXED_EVIDENCE is excluded from the denominator and blocks approval. Neither score is a probability of truth.")
    score_data = _val(result, "score_breakdown", {}) or {}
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
    if _val(ds_data, "counts"):
        st.markdown("**DS outcome counts**")
        st.dataframe([{"Outcome": key, "Claims": value} for key, value in _val(ds_data, "counts", {}).items()], width="stretch", hide_index=True)
        st.caption("Mixed claim IDs: " + (", ".join(_val(ds_data, "mixed_evidence_claim_ids", []) or []) or "none"))
    if evs is not None or ars is not None:
        sc1, sc2 = st.columns(2)
        with sc1:
            st.metric("Overall Evidence Validation Score (EVS)", f"{evs if evs is not None else 0} / 100")
        with sc2:
            st.metric("Overall Answer Relevance Score (ARS)", f"{ars if ars is not None else 0} / 100")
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
    st.markdown(f"**Final Status:** `{status}` — {answer or 'Abstained / Needs more evidence.'}")

    st.markdown("#### 16. Limitations & Missing Experiments")
    lim_items = list(_val(cov, "missing_information", []) or [])
    for r in _val(judgment, "reasons", []) or []:
        lim_items.append(r)
    for w in _val(verification, "warnings", []) or []:
        lim_items.append(w)
    for item in lim_items:
        st.markdown(f"- {item}")

    st.markdown("#### 17. Complete References")
    for idx, ev in enumerate(evidence_list, 1):
        url = _val(ev, "source_url", "")
        title = _val(ev, "source_title") or _val(ev, "source", "Source")
        prov = str(_val(ev, "provider", "")).upper()
        st.markdown(f"{idx}. **[{prov}]** [{title}]({url})")
