"""Deterministic, evidence-based scoring for the Judge (Agent 4).

Everything here is computed from the run's own records: the claims Agent 2 made, the Agent 1 records they cite, and the
independent findings Agent 3 retrieved. No model call and no network access. The functions work on plain data so every
number can be replayed from a stored run and traced back to record IDs.

The scores are operational indicators of evidence quality and relevance, not probabilities of truth.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

SCORING_VERSION = "agent4_deterministic_scoring_v1"

_CATEGORY_SCORE = {
    "EXACT_DIRECT_EVIDENCE": 100,
    "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE": 80,
    "INDIRECT_MECHANISTIC_EVIDENCE": 40,
    "COMPOUND_MENTION_ONLY": 10,
}
_RELEVANT = {"EXACT_DIRECT_EVIDENCE", "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE"}
_VERIFIED_STATUSES = {"COMPLETED", "CLAIM_VERIFICATION_COMPLETED"}
_PARTIAL_STATUSES = {"PARTIALLY_COMPLETED", "HYPOTHESIS_SEARCH_COMPLETED"}
_UNAVAILABLE = {"UNAVAILABLE", "TIMEOUT", "FAILED"}
_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "what", "does", "how", "are", "was", "were", "into", "about",
    "using", "which", "their", "than", "then", "there", "have", "has", "had", "its", "can", "may", "also", "been",
    "include", "including", "evidence", "study", "studies", "adults", "patients", "who", "previously", "experienced",
}
_MOD_STEMS = ("fluor", "chlor", "brom", "iod", "methyl", "ethyl", "hydroxy", "amino", "acetyl", "nitro", "sulf", "phosph")
_SPECIES = re.compile(
    r"\b(?:mice|mouse|murine|rats?|rabbits?|dogs?|pigs?|primates?|zebrafish|humans?|patients?|volunteers?|participants?|"
    r"in vitro|cell lines?|cultured cells?|in vivo|trial|cohort)\b", re.I)
_STUDY_TYPE = re.compile(
    r"\b(?:randomi[sz]ed|randomised|controlled trial|clinical trial|cohort|case-control|cross-sectional|in vitro|in vivo|"
    r"animal model|meta-analysis|systematic review|review)\b", re.I)
_REVIEW = re.compile(r"\b(?:systematic review|meta-analysis|review article|narrative review|editorial)\b", re.I)
_OUTCOME = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|percent|mg|µm|um|nm|mm|fold)|p\s*[<=>]\s*0?\.\d+|\b(?:reduc\w+|increas\w+|decreas\w+|inhibit\w+|"
    r"improv\w+|risk|mortality|bleeding|efficacy|incidence|ic50|hazard ratio|odds ratio)\b", re.I)
_MECHANISM = re.compile(
    r"\b(?:cyclooxygenase|cox-?[12]|prostaglandin\w*|thromboxane|receptor|pathway|inhibit\w+|enzyme|kinase|signalling|"
    r"signaling|binding|target|nf-?[κk]b|metabolism)\b", re.I)


def _f(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _tokens(text: str, minimum: int = 3) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", (text or "").casefold()) if len(t) >= minimum and t not in _STOP}


def _text(record: Mapping[str, Any]) -> str:
    return " ".join(str(record.get("text") or record.get("content") or record.get("abstract") or "").split())


def _title(record: Mapping[str, Any]) -> str:
    return " ".join(str(record.get("source_title") or record.get("title") or "").split())


def _present(term: str, text: str) -> bool:
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(term.casefold())}(?![a-z0-9])", text.casefold()))


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _ground(claim_text: str, record: Mapping[str, Any]) -> tuple[bool, float, bool]:
    """(grounded, token overlap, verbatim) of a claim against one record's text."""
    source = _text(record)
    claim = " ".join(str(claim_text).replace("...", " ").split()).rstrip(".")
    verbatim = bool(claim) and claim.casefold() in source.casefold()
    claim_tokens = {t for t in re.findall(r"[a-z0-9]{4,}", claim.casefold())}
    source_tokens = {t for t in re.findall(r"[a-z0-9]{4,}", source.casefold())}
    overlap = len(claim_tokens & source_tokens) / len(claim_tokens) if claim_tokens else 0.0
    return bool(verbatim or overlap >= 0.6), overlap, verbatim


def query_scope(question: str, router_scope: Mapping[str, Any] | None, compound_name: str = "") -> dict[str, Any]:
    """Requested compounds, modification stems, endpoint terms and focus terms for this question."""
    scope = router_scope or {}
    compounds = [str(c) for c in (scope.get("compounds") or scope.get("requested_compounds") or []) if str(c).strip()]
    if not compounds and compound_name:
        compounds = [compound_name]
    synonyms = scope.get("compound_synonyms") or {}
    aliases = {c: [c, *[str(s) for s in (synonyms.get(c) or []) if str(s).strip()]] for c in compounds}
    mod = scope.get("modification") if isinstance(scope.get("modification"), Mapping) else {}
    mod_words = [str(scope.get("proposed_modification") or ""), str((mod or {}).get("name") or ""),
                 str((mod or {}).get("group") or "")]
    stems: set[str] = set()
    for word in mod_words:
        for token in re.findall(r"[a-z]{4,}", word.casefold()):
            stems.add(next((s for s in _MOD_STEMS if token.startswith(s)), token))
    if not stems and re.search(r"\b(fluor|chlor|brom|methyl|hydroxy|amino|acetyl|nitro)\w*", question, re.I):
        stems = {next(s for s in _MOD_STEMS if m.group(0).casefold().startswith(s))
                 for m in re.finditer(r"\b(?:fluor|chlor|brom|methyl|hydroxy|amino|acetyl|nitro)\w*", question, re.I)}
    modification_requested = bool(stems) or str(scope.get("intent_type") or "").upper() == "CHEMICAL_MODIFICATION"
    endpoint_words = [str(scope.get("pharmacological_endpoint") or ""),
                      *[str(e) for e in (scope.get("endpoints") or [])],
                      *[str(e) for e in (scope.get("proposed_effects") or [])]]
    endpoint_tokens = set().union(*(_tokens(w) for w in endpoint_words)) if endpoint_words else set()
    alias_tokens = set().union(*(_tokens(a) for names in aliases.values() for a in names)) if aliases else set()
    focus = _tokens(question) - alias_tokens - {s for s in stems} - {"adding", "group", "improves", "improve", "effect"}
    return {
        "compounds": compounds, "aliases": aliases, "modification_stems": sorted(stems),
        "modification_requested": modification_requested, "endpoint_tokens": endpoint_tokens,
        "focus_tokens": focus, "targets": [str(t) for t in (scope.get("biological_targets") or [])],
    }


def _mentions_compound(text: str, aliases: Sequence[str]) -> bool:
    return any(_present(a, text) for a in aliases)


def _mentions_modification(text: str, stems: Sequence[str]) -> bool:
    low = text.casefold()
    return any(s in low for s in stems)


def _evs(components: Sequence[tuple[str, int, float]], cap: int | None) -> tuple[int, dict[str, Any]]:
    raw = sum(weight * score for _, weight, score in components) / sum(weight for _, weight, _ in components)
    value = round(raw)
    if cap is not None:
        value = min(value, cap)
    return value, {name: {"weight": weight, "score": round(score)} for name, weight, score in components}


def score_claims(
    *, question: str, claims: Sequence[Mapping[str, Any]], registry: Mapping[str, Mapping[str, Any]],
    agent3_claims: Sequence[Any], agent3_status: str, grounding_checks: Sequence[Mapping[str, Any]] = (),
    router_scope: Mapping[str, Any] | None = None, compound_name: str = "",
) -> dict[str, Any]:
    """Per-claim outcome, EVS and ARS, plus the seven RS component assessments."""
    scope = query_scope(question, router_scope, compound_name)
    a3_by_id = {str(_f(c, "claim_id", "")): c for c in agent3_claims or ()}
    check_by_id = {str(c.get("claim_id", "")): c for c in grounding_checks or ()}
    verification_state = str(agent3_status or "UNAVAILABLE").upper()
    out_claims: dict[str, dict[str, Any]] = {}
    for claim in claims:
        claim_id = str(_f(claim, "claim_id", ""))
        claim_text = str(_f(claim, "text", ""))
        cited_ids = [str(e) for e in (_f(claim, "evidence_ids", []) or [])]
        cited = [(eid, registry[eid]) for eid in cited_ids if eid in registry]
        recorded = {str(r.get("evidence_id")): bool(r.get("claim_grounded_in_text"))
                    for r in (check_by_id.get(claim_id, {}).get("records") or []) if isinstance(r, Mapping)}
        grounded: list[tuple[str, Mapping[str, Any]]] = []
        for eid, rec in cited:
            ok = recorded[eid] if eid in recorded else _ground(claim_text, rec)[0]
            if ok:
                grounded.append((eid, rec))
        relevant = [(e, r) for e, r in grounded if str(r.get("relevance_category")) in _RELEVANT]
        supporting = [(e, r) for e, r in relevant if r.get("stance") == "supporting"]
        contradicting = [(e, r) for e, r in relevant if r.get("stance") == "contradicting"]
        a3 = a3_by_id.get(claim_id)
        a3_status = str(_f(a3, "status", "UNAVAILABLE")).upper() if a3 is not None else "UNAVAILABLE"
        a3_records = list(_f(a3, "records", []) or []) if a3 is not None else []
        a3_sup = len(_f(a3, "supporting_records", []) or []) if a3 is not None else 0
        a3_con = len(_f(a3, "contradicting_records", []) or []) if a3 is not None else 0

        # ---- scientific outcome (same vocabulary and conflict rules as the model-reviewed path) ----
        if a3 is None or (not a3_records and a3_status in _UNAVAILABLE):
            outcome = "VERIFICATION_UNAVAILABLE"
        elif not grounded:
            outcome = "INSUFFICIENT_EVIDENCE"
        elif a3_status == "IRRELEVANT":
            outcome = "NOT_EVALUABLE"
        elif not relevant:
            outcome = "NEUTRAL"
        elif not a3_records:
            outcome = "INSUFFICIENT_EVIDENCE"
        elif contradicting and not supporting:
            outcome = "CONTRADICTED"
        elif supporting and (contradicting or (a3_con and not a3_sup)):
            outcome = "MIXED_EVIDENCE"
        elif supporting:
            exact = any(str(r.get("relevance_category")) == "EXACT_DIRECT_EVIDENCE" for _, r in supporting)
            outcome = "SUPPORTED" if exact and a3_sup > 0 and a3_con == 0 else "PARTIALLY_SUPPORTED"
        else:
            outcome = "NEUTRAL"

        relations = []
        grounded_ids = {e for e, _ in grounded}
        for eid, rec in cited:
            if eid not in grounded_ids:
                relation, why = "UNRELATED", "The claim wording is not found in this record's text."
            elif str(rec.get("relevance_category")) in _RELEVANT and rec.get("stance") == "supporting":
                relation, why = "RELEVANT_SUPPORTING", "Direct/closely related record whose text contains the claim and supports it."
            elif str(rec.get("relevance_category")) in _RELEVANT and rec.get("stance") == "contradicting":
                relation, why = "RELEVANT_CONTRADICTORY", "Direct/closely related record whose text contains the claim and contradicts it."
            else:
                relation, why = "RELEVANT_NEUTRAL", "Record contains the claim but is indirect or neutral to the hypothesis."
            relations.append({"evidence_id": eid, "relation": relation, "rationale": why})

        # ---- EVS: how well the claim is validated by the evidence ----
        grounding_status = check_by_id.get(claim_id, {}).get("status")
        if grounding_status in {"GROUNDED_IN_AGENT1_EVIDENCE", "PARTIALLY_GROUNDED", "NOT_GROUNDED", "NO_CITED_EVIDENCE"}:
            grounding_score = {"GROUNDED_IN_AGENT1_EVIDENCE": 100, "PARTIALLY_GROUNDED": 50}.get(grounding_status, 0)
        else:
            grounding_score = round(100 * len(grounded) / len(cited)) if cited else 0
        quality = max((_CATEGORY_SCORE.get(str(r.get("relevance_category")), 0) for _, r in grounded), default=0)
        if a3 is None or a3_status in _UNAVAILABLE or not a3_records:
            independent = 0
        elif a3_sup and a3_con:
            independent = 50
        elif a3_sup:
            independent = 100
        elif a3_con:
            independent = 0
        else:
            independent = 40
        completeness = 100 if verification_state in _VERIFIED_STATUSES and not _f(a3, "provider_errors", {}) else (
            50 if verification_state in _PARTIAL_STATUSES or verification_state in _VERIFIED_STATUSES else 0)
        any_contradiction = bool(contradicting) or a3_con > 0
        cap = (60 if (supporting or a3_sup) else 25) if any_contradiction else None
        if not grounded:
            cap = min(cap, 25) if cap is not None else 25  # a claim none of its own citations contains is not validated
        evs, evs_parts = _evs([("claim_grounded_in_agent1_records", 30, grounding_score),
                               ("agent1_source_relevance", 30, quality),
                               ("agent3_independent_support", 30, independent),
                               ("verification_completeness", 10, completeness)], cap)

        # ---- ARS: how directly the claim answers the user's question ----
        parts: list[tuple[str, int, float]] = []
        ctokens = _tokens(claim_text)
        if scope["compounds"]:
            hit = sum(1 for names in scope["aliases"].values() if _mentions_compound(claim_text, names))
            parts.append(("requested_compound_named", 20, 100 * hit / len(scope["compounds"])))
        if scope["focus_tokens"]:
            denominator = max(1, min(len(scope["focus_tokens"]), 4))
            parts.append(("question_focus_terms", 40, 100 * min(1.0, len(ctokens & scope["focus_tokens"]) / denominator)))
        modification_missing = False
        if scope["modification_requested"] and scope["modification_stems"]:
            addressed = _mentions_modification(claim_text, scope["modification_stems"])
            modification_missing = not addressed
            parts.append(("requested_modification_addressed", 20, 100.0 if addressed else 0.0))
        if scope["endpoint_tokens"]:
            parts.append(("requested_endpoint_addressed", 20,
                          100 * min(1.0, len(ctokens & scope["endpoint_tokens"]) / max(1, min(len(scope["endpoint_tokens"]), 2)))))
        if parts:
            ars, ars_parts = _evs(parts, 50 if modification_missing else None)
        else:
            ars, ars_parts = 0, {}
        out_claims[claim_id] = {
            "claim_id": claim_id, "outcome": outcome, "evs": evs, "evs_components": evs_parts,
            "evs_cap": cap, "ars": ars, "ars_components": ars_parts,
            "ars_cap": 50 if modification_missing else None,
            "relations": relations, "cited_ids": cited_ids, "grounded_ids": sorted(grounded_ids),
            "agent3": {"status": a3_status, "records": len(a3_records), "supporting": a3_sup, "contradicting": a3_con},
        }
    evs_values = [c["evs"] for c in out_claims.values()]
    ars_values = [c["ars"] for c in out_claims.values()]
    rs_components = _rs_components(claims, registry, out_claims, scope, question)
    return {
        "version": SCORING_VERSION, "claims": out_claims,
        "evs": round(_mean(evs_values)) if evs_values else None,
        "ars": round(_mean(ars_values)) if ars_values else None,
        "rs_components": rs_components, "scope": {k: v for k, v in scope.items() if k != "aliases"} | {
            "endpoint_tokens": sorted(scope["endpoint_tokens"]), "focus_tokens": sorted(scope["focus_tokens"])},
    }


def _rs_components(claims: Sequence[Mapping[str, Any]], registry: Mapping[str, Mapping[str, Any]],
                   scored: Mapping[str, Mapping[str, Any]], scope: Mapping[str, Any], question: str) -> list[dict[str, Any]]:
    cited_ids = list(dict.fromkeys(e for c in claims for e in (_f(c, "evidence_ids", []) or []) if e in registry))
    grounded_ids = list(dict.fromkeys(e for c in scored.values() for e in c["grounded_ids"]))
    ids = grounded_ids or cited_ids
    records = [registry[e] for e in ids]
    joined = " ".join(f"{_title(r)} {_text(r)}" for r in records)

    def build(component_id: str, value: int | None, used: Sequence[str], why: str, status: str = "ASSESSED") -> dict[str, Any]:
        if status == "ASSESSED" and (value is None or not used):
            status, value = "PARTIAL", None
        if status != "ASSESSED":
            value = None
        return {"component_id": component_id, "value": value, "evidence_ids": list(used)[:8], "rationale": why,
                "assessment_status": status}

    if not grounded_ids and cited_ids:
        # Records were cited but none contains the claim: nothing the claim says is evidenced, so the dimensions that
        # depend on the evidence score 0 (assessed, not missing). Dimensions the question does not ask for stay N/A.
        why = "No cited record contains the claim's wording, so this dimension cannot be credited."
        wants_modification = scope["modification_requested"] and bool(scope["modification_stems"])
        wants_target = bool({t.casefold() for t in scope["targets"]}) or bool(re.search(_MECHANISM, question))
        return [
            build("objective_endpoint", 0, cited_ids, why),
            build("compound_identity", 0, cited_ids, why),
            build("modification_combination", 0 if wants_modification else None, cited_ids if wants_modification else [],
                  why if wants_modification else "No chemical modification or combination was requested.",
                  "ASSESSED" if wants_modification else "NOT_APPLICABLE"),
            build("target_pathway", 0 if wants_target else None, cited_ids if wants_target else [],
                  why if wants_target else "The question does not concern a target or pathway.",
                  "ASSESSED" if wants_target else "NOT_APPLICABLE"),
            build("model_species_conditions", 0, cited_ids, why),
            build("measured_outcome", 0, cited_ids, why),
            build("claim_finding_correspondence", 0, cited_ids, why),
        ]
    if not records:
        reason = "No cited Agent 1 record could be examined for this component."
        return [build(cid, None, [], reason, "PARTIAL") for cid in (
            "objective_endpoint", "compound_identity", "modification_combination", "target_pathway",
            "model_species_conditions", "measured_outcome", "claim_finding_correspondence")]

    out: list[dict[str, Any]] = []
    # objective endpoint
    endpoint = scope["endpoint_tokens"] or scope["focus_tokens"]
    if endpoint:
        hit = sorted(t for t in endpoint if t in _tokens(joined))
        holders = [e for e in ids if _tokens(f"{_title(registry[e])} {_text(registry[e])}") & set(hit)]
        out.append(build("objective_endpoint", round(4 * min(1.0, len(hit) / max(1, min(len(endpoint), 4)))), holders or ids,
                         f"{len(hit)} of the {len(endpoint)} question/endpoint terms appear in the cited records"
                         + (f": {', '.join(hit[:5])}." if hit else ".")))
    else:
        out.append(build("objective_endpoint", None, ids, "The question states no assessable endpoint.", "PARTIAL"))
    # compound identity
    if scope["compounds"]:
        found = [c for c, names in scope["aliases"].items() if _mentions_compound(joined, names)]
        holders = [e for e in ids if any(_mentions_compound(f"{_title(registry[e])} {_text(registry[e])}", n)
                                         for n in scope["aliases"].values())]
        out.append(build("compound_identity", round(4 * len(found) / len(scope["compounds"])), holders or ids,
                         f"{len(found)} of {len(scope['compounds'])} requested compound(s) are named in the cited records."))
    else:
        out.append(build("compound_identity", None, ids, "No requested compound was identified.", "PARTIAL"))
    # modification / combination
    if scope["modification_requested"] and scope["modification_stems"]:
        stems = scope["modification_stems"]
        best, holders = 0, []
        for e in ids:
            rec = registry[e]
            text = f"{_title(rec)} {_text(rec)}"
            if not _mentions_modification(text, stems):
                continue
            near = any(
                _mentions_compound(text[max(0, m.start() - 140): m.end() + 140], n)
                for m in re.finditer("|".join(map(re.escape, stems)), text.casefold())
                for n in scope["aliases"].values())
            category = str(rec.get("relevance_category"))
            level = (4 if category == "EXACT_DIRECT_EVIDENCE" and near else 3 if category in _RELEVANT and near
                     else 1 if near else 0)
            holders.append(e)
            best = max(best, level)
        out.append(build("modification_combination", best, holders or ids,
                         "The requested modification is documented with the compound in the cited records."
                         if best >= 3 else "The cited records do not document the requested modification of the requested compound."
                         if not holders else "The modification term appears in the cited records but not as a documented modification of the requested compound."))
    else:
        out.append(build("modification_combination", None, [], "No chemical modification or combination was requested.",
                         "NOT_APPLICABLE"))
    # target / pathway
    targets = {t.casefold() for t in scope["targets"]}
    mechanism = {m.group(0).casefold() for m in _MECHANISM.finditer(joined)}
    if targets or re.search(_MECHANISM, question):
        value = min(4, len(mechanism) + sum(1 for t in targets if t in joined.casefold()))
        out.append(build("target_pathway", value, ids, f"{len(mechanism)} mechanism/target term(s) found in the cited records."))
    else:
        out.append(build("target_pathway", None, [], "The question does not concern a target or pathway.", "NOT_APPLICABLE"))
    # model / species / conditions
    species = {m.group(0).casefold() for m in _SPECIES.finditer(joined)}
    meta = {str(registry[e].get(k)) for e in ids for k in ("experimental_model", "species") if registry[e].get(k)}
    out.append(build("model_species_conditions", min(4, len(species | {m.casefold() for m in meta})), ids,
                     "Species/model terms reported in the cited records: " + (", ".join(sorted(species | meta)[:5]) or "none") + "."))
    # measured outcome
    outcome_hits = {m.group(0).casefold() for m in _OUTCOME.finditer(joined)}
    out.append(build("measured_outcome", min(4, (len(outcome_hits) + 1) // 2 if outcome_hits else 0), ids,
                     f"{len(outcome_hits)} measured-outcome expression(s) found in the cited records."))
    # claim/finding correspondence
    levels = []
    for claim in claims:
        best = 0.0
        for eid in (_f(claim, "evidence_ids", []) or []):
            if eid in registry:
                _, overlap, verbatim = _ground(str(_f(claim, "text", "")), registry[eid])
                best = max(best, 1.0 if verbatim else overlap)
        levels.append(best)
    mean_overlap = _mean(levels) or 0.0
    value = 4 if mean_overlap >= 0.95 else 3 if mean_overlap >= 0.6 else 2 if mean_overlap >= 0.3 else 1 if mean_overlap > 0 else 0
    out.append(build("claim_finding_correspondence", value, cited_ids or ids,
                     f"Claim wording overlaps its cited record text by {round(100 * mean_overlap)}% on average."))
    return out


def audit_items(*, claims: Sequence[Mapping[str, Any]], registry: Mapping[str, Mapping[str, Any]],
                scored: Mapping[str, Mapping[str, Any]], scope: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The seven mandatory audit checks, derived from the cited literature records."""
    cited_ids = list(dict.fromkeys(e for c in scored.values() for e in c["grounded_ids"] if e in registry))
    literature = [e for e in cited_ids
                  if (str(registry[e].get("provider", "")).lower().replace(" ", "") in {"pubmed", "europepmc"}
                      or str(registry[e].get("retrieval_agent", "")).lower() == "agent3")
                  and _text(registry[e]) and _text(registry[e]).casefold() != _title(registry[e]).casefold()]
    primary = [e for e in literature if not _REVIEW.search(f"{_title(registry[e])} {_text(registry[e])}")
               and "review" not in str(registry[e].get("study_type") or "").lower()]

    def texts(ids: Sequence[str]) -> str:
        return " ".join(f"{_title(registry[e])} {_text(registry[e])}" for e in ids)

    def item(audit_id: str, expected: str, ids: Sequence[str], passed: bool | None, observed: str,
             applicable: bool = True) -> dict[str, Any]:
        if not applicable:
            return {"audit_item": audit_id, "expected": expected, "observed": "Not requested by this question.", "evidence_ids": [],
                    "rationale": "Not requested by this question.", "status": "NOT_APPLICABLE"}
        if not primary:
            return {"audit_item": audit_id, "expected": expected, "observed": "No primary-study literature record was cited.",
                    "evidence_ids": [], "rationale": "The audit needs a cited primary study record with source text.",
                    "status": "NOT_EVALUABLE"}
        return {"audit_item": audit_id, "expected": expected, "observed": observed, "evidence_ids": list(ids)[:8],
                "rationale": "Derived from the cited records' own text." if passed else
                "Not established by the cited records' own text.", "status": "PASS" if passed else "PARTIAL"}

    body = texts(primary)
    compounds = scope["compounds"]
    modification_documented = False
    if scope["modification_requested"] and scope["modification_stems"]:
        pattern = "|".join(map(re.escape, scope["modification_stems"]))
        for e in primary:
            if str(registry[e].get("relevance_category")) not in _RELEVANT:
                continue
            text = f"{_title(registry[e])} {_text(registry[e])}"
            if any(_mentions_compound(text[max(0, m.start() - 140): m.end() + 140], n)
                   for m in re.finditer(pattern, text.casefold()) for n in scope["aliases"].values()):
                modification_documented = True
                break
    named = [c for c, names in scope["aliases"].items() if _mentions_compound(body, names)]
    outcomes = [c["outcome"] for c in scored.values()]
    grounded_all = all(c["grounded_ids"] for c in scored.values()) if scored else False
    return [
        item("compound_identity", "Requested compound(s) named in a primary study", primary,
             bool(compounds) and len(named) == len(compounds), f"Named: {', '.join(named) or 'none'}."),
        item("modification_or_combination", "Requested modification documented in a primary study", primary,
             modification_documented,
             "The modification is documented with the compound in a direct/closely related study." if modification_documented
             else "No direct or closely related study documents the modification of the compound.",
             applicable=bool(scope["modification_requested"])),
        item("experimental_endpoint", "Requested endpoint measured", primary,
             bool(scope["endpoint_tokens"] or scope["focus_tokens"]) and bool(
                 (scope["endpoint_tokens"] or scope["focus_tokens"]) & _tokens(body)),
             "Endpoint terms found." if (scope["endpoint_tokens"] or scope["focus_tokens"]) & _tokens(body) else "Endpoint terms not found."),
        item("experimental_model_species", "Model or species reported", primary, bool(_SPECIES.search(body)),
             "Model/species reported." if _SPECIES.search(body) else "No model/species reported."),
        item("study_type", "Study design stated", primary, bool(_STUDY_TYPE.search(body)),
             "Study design stated." if _STUDY_TYPE.search(body) else "Study design not stated."),
        item("measured_outcomes", "Measured outcomes reported", primary, bool(_OUTCOME.search(body)),
             "Outcome measures reported." if _OUTCOME.search(body) else "No outcome measure reported."),
        item("conclusion_scope", "Claims stay within what the source states", primary,
             grounded_all and not any(o in {"INSUFFICIENT_EVIDENCE", "NOT_EVALUABLE"} for o in outcomes),
             "Claim wording is found in the cited records." if grounded_all else "Claim wording is not found in its cited records."),
    ]
