"""Agent 1 — Direct-Evidence-First & Knowledge-Graph-Guided Retrieval Orchestrator (v3.0).

Implements:
  1. Direct hypothesis evidence search (combinations, modifications, formulations, endpoints)
  2. Individual compound investigation (PubChem, DailyMed, toxicity context, pharmacology)
  3. Related scientific work prioritized by target/pathway/endpoint/model
  4. Evidence-Gap Controller triggering NetworkX Knowledge-Graph-Guided discovery
  5. 6-tier evidence prioritization, deduplication, provenance, and EvidencePackage output
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Callable, Sequence

import requests

from agents.agent0_router import (
    FORMULATION_CUES,
    INTENT_CLASS_LOOKUP,
    INTENT_FORMULATION_CHANGE,
    COMMON_KNOWN_DRUGS,
    KNOWN_SYNONYMS,
    RouterResult,
    WORKFLOW_A,
    extract_all_compounds,
    route_query,
)
from agents.retrieval.question_focus import FOCUSED_LOOKUPS, lookup_query, rank_lookup
from agents.knowledge_graph import KnowledgeGraphEngine
from agents.literature_verification_agent import LiteratureVerificationAgent
from agents.retrieval.dailymed_connector import dailymed_to_source_records, get_drug_label
from agents.retrieval.fda_inactive_ingredients import (
    fda_iid_to_source_records,
    search_inactive_ingredients,
)
from agents.retrieval.pubchem_connector import (
    extract_toxicity_contexts,
    lookup_compound,
    pubchem_to_source_records,
)
from agents.retrieval.source_record import (
    EvidenceCoverage,
    EvidencePackage,
    SourceRecord,
    StudyCompoundLink,
    ToxicityContext,
    make_source_record,
)

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 10

_TOKEN_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "what", "does",
    "how", "are", "was", "were", "into", "about", "using", "drug", "compound",
    "introducing", "introduce", "molecule", "molecules", "can", "could", "improve",
    "improves", "properties", "property", "scientific", "hypothesis", "study", "studies",
}

_ENDPOINT_TERMS = {
    "metabolic stability": ("metabolic stability", "metabolism", "stability"),
    "binding affinity": ("binding affinity", "affinity", "binding"),
    "pharmacokinetic properties": ("pharmacokinetic", "pharmacokinetics", "pk"),
    "pharmacokinetics": ("pharmacokinetic", "pharmacokinetics", "pk"),
    "anti-inflammatory activity": ("anti-inflammatory", "inflammation", "prostaglandin", "cyclooxygenase", "cox-1", "cox-2"),
    "anti-inflammatory": ("anti-inflammatory", "inflammation", "prostaglandin", "cyclooxygenase", "cox-1", "cox-2"),
}

_CONTRADICTION_TERMS = ("no significant difference", "failed to", "did not improve", "no effect", "ineffective", "contradict", "lack of efficacy")
_SUPPORT_TERMS = ("improved", "enhanced", "inhibited", "reduced", "significant", "effective", "synergistic", "demonstrated")
_EXP_MODEL_PATTERNS = (
    ("human U937 cell line", r"\b(?:human\s+)?u937\b"),
    ("in vitro", r"\bin\s+vitro\b"),
    ("in vivo", r"\bin\s+vivo\b"),
    ("clinical trial", r"\bclinical\s+trial\b"),
    ("mice", r"\bmice\b"),
    ("mouse", r"\bmouse\b"),
    ("rats", r"\brats\b"),
    ("rat", r"\brat\b"),
    ("human", r"\bhumans?\b|\bpatients\b"),
    ("cell line", r"\bcell\s+line\b"),
)


@dataclass(frozen=True)
class RetrievalResult:
    """Structured output from Agent 1 retrieval orchestrator."""

    question: str
    compound_name: str
    workflow: str
    intent_type: str
    selected_sources: list[str]
    source_records: list[SourceRecord]
    compound_data: dict[str, Any]
    dailymed_data: dict[str, Any]
    source_status: dict[str, str] = field(default_factory=dict)
    adapter_errors: dict[str, str] = field(default_factory=dict)
    provider_timings: list[dict[str, Any]] = field(default_factory=list)
    evidence_package: EvidencePackage | None = None
    graph_data: dict[str, Any] = field(default_factory=dict)


class KnowledgeAgent:
    """Direct-Evidence-First & KG-Guided Retrieval Orchestrator (Agent 1)."""

    def __init__(
        self,
        *,
        literature_agent: LiteratureVerificationAgent | None = None,
        kg_engine: KnowledgeGraphEngine | None = None,
        top_k: int = DEFAULT_TOP_K,
        enable_kg_fallback: bool = True,
        research_agent: Any = None,
    ) -> None:
        # ``research_agent`` is the ChemLLM tool-using Agent 1 (Workflow B). Workflow A and
        # callers that do not configure one keep the deterministic retrieval path.
        self.research_agent = research_agent
        self._literature_agent = literature_agent or LiteratureVerificationAgent(max_results_per_provider=5)
        self._kg_engine = kg_engine
        self.top_k = top_k
        self.enable_kg_fallback = bool(enable_kg_fallback)
        self._last_retrieval: RetrievalResult | None = None

    def load_documents(self) -> None:
        """No-op retained for backward compatibility; retrieval is live via APIs."""
        return None

    @staticmethod
    def _profile_call(
        provider_timings: list[dict[str, Any]],
        *,
        provider: str,
        operation: str,
        query: str,
        callback: Callable[[], Any],
    ) -> Any:
        """Measure one sequential provider-adapter call without changing its result."""
        started = time.perf_counter()
        outcome = "COMPLETED"
        record_count: int | None = None
        try:
            result = callback()
            if isinstance(result, (list, tuple)):
                record_count = len(result)
                outcome = "RECORDS_FOUND" if record_count else "NO_RECORDS"
            elif isinstance(result, dict):
                if "label_status" in result:
                    outcome = str(result.get("label_status") or "UNKNOWN")
                elif "found" in result:
                    outcome = ("AVAILABLE" if result.get("found") else
                               str(result.get("status") or "NOT_FOUND").upper())
                    record_count = 1 if result.get("found") else 0
                elif str(result.get("status", "")).upper() in {
                    "AVAILABLE", "UNAVAILABLE", "ERROR", "TIMEOUT", "NOT_FOUND", "EMPTY_RESULTS",
                }:
                    outcome = str(result.get("status")).upper()
            return result
        except requests.Timeout:
            outcome = "TIMEOUT"
            raise
        except Exception:
            outcome = "ERROR"
            raise
        finally:
            provider_timings.append({
                "sequence": len(provider_timings) + 1,
                "provider": provider,
                "operation": operation,
                "query": str(query)[:300],
                "elapsed_ms": round((time.perf_counter() - started) * 1000),
                "outcome": outcome,
                "record_count": record_count,
                "adapter_call_count": 1,
                "retry_count": 0,
                "execution_mode": "SEQUENTIAL",
            })

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        tokens = re.findall(r"[a-z0-9]{3,}", (text or "").lower())
        return {t for t in tokens if t not in _TOKEN_STOP}

    @staticmethod
    def _classify_stance_and_model(text: str, provider: str) -> tuple[str, str, str]:
        low = (text or "").lower()
        stance = "neutral"
        if any(t in low for t in _CONTRADICTION_TERMS):
            stance = "contradicting"
        elif any(t in low for t in _SUPPORT_TERMS):
            stance = "supporting"

        model = next((label for label, pattern in _EXP_MODEL_PATTERNS if re.search(pattern, low, re.I)), "")
        directness = (
            "regulatory" if provider in {"dailymed", "fda_inactive"}
            else "direct_experimental" if model
            else "indirect_mechanistic"
        )
        return stance, model, directness

    @staticmethod
    def _select_sources(question: str, intent_type: str, workflow: str) -> list[str]:
        lowered = (question or "").lower()
        needs_fda_iid = (
            intent_type == INTENT_FORMULATION_CHANGE
            or any(cue in lowered for cue in FORMULATION_CUES)
        )
        if workflow == WORKFLOW_A:
            sources = ["pubchem", "dailymed"]
            if intent_type in FOCUSED_LOOKUPS or "toxicity" in lowered or "adverse" in lowered or "safety" in lowered:
                sources.extend(["pubmed", "europepmc"])
            if needs_fda_iid:
                sources.append("fda_inactive")
            return sources

        sources = ["pubchem", "dailymed", "pubmed", "europepmc"]
        if needs_fda_iid:
            sources.append("fda_inactive")
        return sources

    def retrieve_factual(
        self,
        question: str,
        *,
        compound_name: str = "",
        intent_type: str = "",
        router_result: RouterResult | dict[str, Any] | None = None,
        top_k: int | None = None,
        run_id: str = "",
    ) -> RetrievalResult:
        """Workflow A entry point; factual records only, with no KG or similarity pass."""
        return self.retrieve(
            question, compound_name=compound_name, intent_type=intent_type,
            workflow=WORKFLOW_A, router_result=router_result, top_k=top_k,
            run_id=run_id,
        )

    def retrieve_hypothesis(
        self,
        question: str,
        *,
        compound_name: str = "",
        intent_type: str = "",
        router_result: RouterResult | dict[str, Any] | None = None,
        top_k: int | None = None,
        run_id: str = "",
    ) -> RetrievalResult:
        """Workflow B entry point.

        With a configured ChemLLM research agent (and a validated Agent 0 query object) the
        autonomous tool loop runs; otherwise the deterministic direct-first path is used.
        """
        router_dict = (
            router_result if isinstance(router_result, dict)
            else vars(router_result) if router_result is not None else {}
        )
        research_query = router_dict.get("research_query")
        if self.research_agent is not None and research_query:
            result = self.research_agent.run(
                question, research_query=research_query, run_id=run_id or uuid.uuid4().hex,
                workflow="B", intent_type=intent_type, top_k=top_k or self.top_k,
                router_extraction=router_dict,
            )
            self._last_retrieval = result
            return result
        return self.retrieve(
            question, compound_name=compound_name, intent_type=intent_type,
            workflow="B", router_result=router_result, top_k=top_k, run_id=run_id,
        )

    @staticmethod
    def _deduplicate(records: list[SourceRecord]) -> list[SourceRecord]:
        seen_pmids: set[str] = set()
        seen_pmcids: set[str] = set()
        seen_hashes: set[str] = set()
        seen_titles: set[tuple[str, str]] = set()
        unique: list[SourceRecord] = []

        for rec in records:
            if rec.pmid and rec.pmid in seen_pmids:
                continue
            if rec.pmc_id and rec.pmc_id in seen_pmcids:
                continue
            if rec.content_hash and rec.content_hash in seen_hashes:
                continue
            title_key = (rec.provider, rec.title.lower().strip())
            if rec.title and title_key in seen_titles:
                continue

            if rec.pmid:
                seen_pmids.add(rec.pmid)
            if rec.pmc_id:
                seen_pmcids.add(rec.pmc_id)
            if rec.content_hash:
                seen_hashes.add(rec.content_hash)
            if rec.title:
                seen_titles.add(title_key)
            unique.append(rec)
        return unique

    @staticmethod
    def _classify_relevance_category(
        rec: SourceRecord,
        compounds: Sequence[str],
        endpoints: Sequence[str],
        proposed_mod: str | None,
    ) -> str:
        """Classify a SourceRecord into the 5-level scientific relevance taxonomy."""
        text = f"{rec.title} {rec.content}".lower()
        comp_lows = [c.lower().strip() for c in compounds if c]
        ep_lows = [e.lower().strip() for e in endpoints if e]
        has_comp = any(
            re.search(rf"(?<![A-Za-z0-9]){re.escape(c)}(?![A-Za-z0-9])", text, re.I)
            for c in comp_lows
        )
        has_ep = any(
            any(term in text for term in _ENDPOINT_TERMS.get(e, (e,)))
            for e in ep_lows
        ) if ep_lows else True

        # Detect unrelated plant-extract / comparator-control papers
        unrelated_control = any(
            marker in text for marker in ("plant extract", "root extract", "methanolic extract", "compared to aspirin", "positive control", "benth.")
        )

        if proposed_mod:
            mod_low = proposed_mod.casefold()
            mod_pattern = (
                r"\b(?:fluor\w*|trifluoromethyl\w*|cf3)\b" if "fluor" in mod_low else
                rf"\b{re.escape(mod_low)}\w*\b"
            )
            has_mod = bool(re.search(mod_pattern, text, re.I))
            has_modified_target_identity = False
            for compound in comp_lows:
                target = re.escape(compound)
                explicit_patterns = (
                    rf"\b(?:fluoro|fluorinated|fluorine[- ]substituted|trifluoromethylated)[- ]+{target}\b",
                    rf"\b{target}[- ](?:fluoro|fluorinated)\b",
                    rf"\b{target}\b[^.;:!?]{{0,60}}\b(?:derivative|analog|analogue|substitut\w*|modif\w*)\b"
                    rf"[^.;:!?]{{0,50}}\b(?:fluor\w*|trifluoromethyl\w*|cf3)\b",
                )
                if any(re.search(pattern, text, re.I) for pattern in explicit_patterns):
                    has_modified_target_identity = True
                    break
            literature_record = rec.provider.lower() in {"pubmed", "europepmc"}
            has_experimental_model = bool(rec.experimental_model)
            measured_endpoint = has_ep or any(
                term in text for endpoint in ep_lows for term in _ENDPOINT_TERMS.get(endpoint, ())
            )
            if (comp_lows and has_modified_target_identity and measured_endpoint and literature_record
                    and has_experimental_model and not unrelated_control):
                return "EXACT_DIRECT_EVIDENCE"
            if has_mod and measured_endpoint and literature_record and has_experimental_model:
                return "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE"
            if rec.provider in {"pubchem", "dailymed"} or (comp_lows and any(
                tp in text for tp in ("cox-1", "cox-2", "prostaglandin", "nf-kb", "cyclooxygenase")
            )):
                return "INDIRECT_MECHANISTIC_EVIDENCE"
            if unrelated_control or has_comp:
                return "COMPOUND_MENTION_ONLY"
            return "IRRELEVANT_EVIDENCE"

        if len(comp_lows) >= 2:
            all_present = all(c in text for c in comp_lows[:2])
            if all_present and has_ep and not unrelated_control:
                return "EXACT_DIRECT_EVIDENCE"
            if all_present:
                return "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE"
            if has_comp:
                return "COMPOUND_MENTION_ONLY"
            return "IRRELEVANT_EVIDENCE"

        if (has_comp and has_ep and rec.provider in {"pubmed", "europepmc"}
                and bool(rec.experimental_model) and not unrelated_control):
            return "EXACT_DIRECT_EVIDENCE"
        if rec.provider in {"pubchem", "dailymed"} or any(tp in text for tp in ("cox-1", "cox-2", "prostaglandin", "nf-kb", "ampk", "cyp2e1")):
            return "INDIRECT_MECHANISTIC_EVIDENCE"
        if has_comp:
            return "COMPOUND_MENTION_ONLY"
        return "IRRELEVANT_EVIDENCE"

    @staticmethod
    def _record_covers_endpoint(record: SourceRecord, endpoint: str) -> bool:
        text = f"{record.title} {record.content}".casefold()
        return any(term in text for term in _ENDPOINT_TERMS.get(endpoint.casefold(), (endpoint.casefold(),)))

    def _rank_records(
        self,
        records: list[SourceRecord],
        question: str,
        compounds: Sequence[str],
        endpoints: Sequence[str],
        proposed_mod: str | None,
        workflow: str,
    ) -> list[SourceRecord]:
        """6-tier prioritization separate from EVS/ARS, respecting relevance categories."""
        q_tokens = self._tokenize(question)
        comp_lows = [c.lower().strip() for c in compounds if c]
        ep_lows = [e.lower().strip() for e in endpoints if e]

        category_weights = {
            "EXACT_DIRECT_EVIDENCE": 2.00,
            "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE": 1.60,
            "INDIRECT_MECHANISTIC_EVIDENCE": 1.25,
            "COMPOUND_MENTION_ONLY": 0.45,
            "IRRELEVANT_EVIDENCE": 0.10,
        }
        provider_weights = (
            {"pubchem": 1.35, "dailymed": 1.30, "fda_inactive": 1.15, "pubmed": 1.05, "europepmc": 1.05}
            if workflow == WORKFLOW_A
            else {"pubmed": 1.25, "europepmc": 1.25, "dailymed": 1.15, "pubchem": 1.10, "fda_inactive": 1.10}
        )

        scored: list[SourceRecord] = []
        for rec in records:
            cat = self._classify_relevance_category(rec, compounds, endpoints, proposed_mod)
            text = f"{rec.title} {rec.content}".lower()
            r_tokens = self._tokenize(text)
            overlap = len(q_tokens & r_tokens) / max(len(q_tokens), 1) if q_tokens else 0.0
            comp_hits = sum(1 for c in comp_lows if c in text)
            ep_hits = sum(1 for e in ep_lows if e in text)
            cat_w = category_weights.get(cat, 0.5)
            prov_w = provider_weights.get(rec.provider, 1.0)
            exp_bonus = 0.25 if rec.experimental_model else 0.0
            score = round(cat_w * prov_w * (0.4 + overlap + 0.25 * comp_hits + 0.20 * ep_hits + exp_bonus), 4)
            scored.append(replace(rec, relevance_score=score, relevance_category=cat))
        scored.sort(key=lambda r: r.relevance_score, reverse=True)
        return scored

    def _fetch_literature(
        self,
        query: str,
        compound_label: str,
        *,
        tier: str,
        source_status: dict[str, str],
        adapter_errors: dict[str, str],
        use_pubmed: bool = True,
        use_europepmc: bool = True,
        provider_timings: list[dict[str, Any]] | None = None,
    ) -> list[SourceRecord]:
        out: list[SourceRecord] = []
        if use_pubmed:
            try:
                pm_records = self._profile_call(
                    provider_timings if provider_timings is not None else [],
                    provider="pubmed", operation=f"{tier}_literature_search", query=query,
                    callback=lambda: self._literature_agent._search_pubmed(query),
                )
                if pm_records:
                    source_status["pubmed"] = "AVAILABLE"
                else:
                    source_status.setdefault("pubmed", "EMPTY_RESULTS")
                for rec in pm_records:
                    body = rec.abstract or f"{rec.title} ({rec.journal}, {rec.year})."
                    stance, model, directness = self._classify_stance_and_model(body, "pubmed")
                    out.append(
                        make_source_record(
                            provider="pubmed",
                            source_url=rec.source_url,
                            title=rec.title,
                            content=body,
                            compound_name=compound_label,
                            pmid=rec.pmid or None,
                            pmc_id=rec.pmcid or None,
                            doi=getattr(rec, "doi", None) or None,
                            max_content_chars=12000,
                            evidence_tier=tier,
                            evidence_directness=directness,
                            stance=stance,
                            experimental_model=model,
                            metadata={"authors": rec.authors[:5], "year": rec.year, "journal": rec.journal,
                                      "query": query, "abstract_available": bool(rec.abstract.strip())},
                        )
                    )
            except requests.Timeout as exc:
                if source_status.get("pubmed") != "AVAILABLE":
                    source_status["pubmed"] = "TIMEOUT"
                adapter_errors["pubmed"] = type(exc).__name__
            except Exception as exc:
                if source_status.get("pubmed") != "AVAILABLE":
                    source_status["pubmed"] = "ERROR"
                adapter_errors["pubmed"] = type(exc).__name__

        if use_europepmc:
            try:
                epmc_records = self._profile_call(
                    provider_timings if provider_timings is not None else [],
                    provider="europepmc", operation=f"{tier}_literature_search", query=query,
                    callback=lambda: self._literature_agent._search_europe_pmc(query),
                )
                if epmc_records:
                    source_status["europepmc"] = "AVAILABLE"
                else:
                    source_status.setdefault("europepmc", "EMPTY_RESULTS")
                for rec in epmc_records:
                    body = rec.abstract or f"{rec.title} ({rec.journal}, {rec.year})."
                    stance, model, directness = self._classify_stance_and_model(body, "europepmc")
                    out.append(
                        make_source_record(
                            provider="europepmc",
                            source_url=rec.source_url,
                            title=rec.title,
                            content=body,
                            compound_name=compound_label,
                            pmid=rec.pmid or None,
                            pmc_id=rec.pmcid or None,
                            doi=getattr(rec, "doi", None) or None,
                            max_content_chars=12000,
                            evidence_tier=tier,
                            evidence_directness=directness,
                            stance=stance,
                            experimental_model=model,
                            metadata={"authors": rec.authors[:5], "year": rec.year, "journal": rec.journal,
                                      "doi": rec.doi, "query": query,
                                      "abstract_available": bool(rec.abstract.strip())},
                        )
                    )
            except requests.Timeout as exc:
                if source_status.get("europepmc") != "AVAILABLE":
                    source_status["europepmc"] = "TIMEOUT"
                adapter_errors["europepmc"] = type(exc).__name__
            except Exception as exc:
                if source_status.get("europepmc") != "AVAILABLE":
                    source_status["europepmc"] = "ERROR"
                adapter_errors["europepmc"] = type(exc).__name__
        return out

    def _build_direct_queries(
        self,
        question: str,
        compounds: Sequence[str],
        endpoints: Sequence[str],
        excipients: Sequence[str],
        proposed_mod: str | None,
    ) -> list[str]:
        queries: list[str] = []
        if len(compounds) >= 2:
            c1, c2 = compounds[0], compounds[1]
            if endpoints:
                queries.append(f'"{c1}" AND "{c2}" AND "{endpoints[0]}"')
            queries.append(
                f'"{c1}" AND "{c2}" AND '
                '(interaction OR coadministration OR "co-administration" OR concomitant OR "taken together")'
            )
            queries.append(f'"{c1}" AND "{c2}"')
        elif len(compounds) == 1:
            c1 = compounds[0]
            if proposed_mod:
                # Require modification term alongside parent compound; never query bare parent + endpoint as "direct"
                queries.append(f'"{c1}" AND "{proposed_mod}"')
                queries.append(f'("{c1}" OR "salicylate") AND ("{proposed_mod}" OR "fluorinated" OR "trifluoromethyl")')
            elif excipients:
                queries.append(f'"{c1}" AND "{excipients[0]}"')
            elif endpoints:
                queries.append(f'"{c1}" AND "{endpoints[0]}"')
        elif proposed_mod:
            if "fluor" in proposed_mod.casefold():
                mod_terms = '("fluorination" OR "fluorinated" OR "fluoro" OR "fluorine")'
            else:
                mod_terms = f'("{proposed_mod}" OR "{proposed_mod}ated" OR "{proposed_mod}ation")'
            endpoint_terms = list(dict.fromkeys(
                term for endpoint in endpoints
                for term in _ENDPOINT_TERMS.get(endpoint.casefold(), (endpoint,))
            ))
            if endpoint_terms:
                endpoint_query = " OR ".join(f'"{term}"' for term in endpoint_terms[:8])
                queries.append(f"{mod_terms} AND ({endpoint_query})")
            else:
                queries.append(mod_terms)

        if not queries:
            q_words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", (question or "").lower()) if w not in _TOKEN_STOP][:4]
            if q_words:
                queries.append(" AND ".join(f'"{w}"' for w in q_words))
        return queries[:3]

    def _evaluate_coverage(
        self,
        records: Sequence[SourceRecord],
        compounds: Sequence[str],
        endpoints: Sequence[str],
        proposed_mod: str | None,
        graph_fallback_triggered: bool,
    ) -> EvidenceCoverage:
        covered: list[str] = []
        missing: list[str] = []
        for comp in compounds:
            clow = comp.lower()
            if any(clow in f"{r.title} {r.content}".lower() for r in records):
                covered.append(comp)
            else:
                missing.append(comp)

        relevant_recs = [
            r for r in records
            if r.relevance_category in {"EXACT_DIRECT_EVIDENCE", "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE", "INDIRECT_MECHANISTIC_EVIDENCE"}
        ]
        ep_covered = [
            ep for ep in endpoints
            if any(self._record_covers_endpoint(r, ep) for r in relevant_recs)
        ]
        direct_found = any(r.relevance_category == "EXACT_DIRECT_EVIDENCE" for r in records)
        exp_present = any(bool(r.experimental_model) for r in relevant_recs)
        supp = sum(1 for r in relevant_recs if r.stance == "supporting")
        contr = sum(1 for r in relevant_recs if r.stance == "contradicting")

        missing_info: list[str] = []
        if missing:
            missing_info.append(f"Missing compound records: {', '.join(missing)}")
        if proposed_mod and not direct_found:
            missing_info.append(f"No direct experimental study found for {proposed_mod}-modified {compounds[0] if compounds else 'compound'}.")
        if endpoints and not ep_covered:
            missing_info.append(f"Requested endpoints not covered by relevant studies: {', '.join(endpoints)}")
        if not direct_found:
            missing_info.append("No EXACT_DIRECT_EVIDENCE retrieved; only indirect/related or compound-mention records available.")

        endpoint_complete = not endpoints or set(ep_covered) == set(endpoints)
        status = (
            "SUFFICIENT" if (not missing and endpoint_complete and direct_found and exp_present)
            else "PARTIAL" if relevant_recs
            else "INSUFFICIENT"
        )
        return EvidenceCoverage(
            compounds_covered=covered,
            compounds_missing=missing,
            direct_evidence_found=direct_found,
            endpoints_covered=ep_covered,
            experimental_models_present=exp_present,
            supporting_count=supp,
            contradicting_count=contr,
            graph_fallback_triggered=graph_fallback_triggered,
            missing_information=missing_info,
            sufficiency_status=status,
        )

    def retrieve(
        self,
        question: str,
        compound_name: str = "",
        *,
        intent_type: str = "",
        workflow: str = "B",
        router_result: RouterResult | dict[str, Any] | None = None,
        top_k: int | None = None,
        run_id: str = "",
    ) -> RetrievalResult:
        """Orchestrate 4-tier Direct-First + KG-Guided retrieval and emit EvidencePackage."""
        limit = top_k or self.top_k
        router_dict = (
            router_result if isinstance(router_result, dict)
            else vars(router_result) if router_result is not None
            else {}
        )
        compounds = list(router_dict.get("compounds") or [])
        if not compounds:
            compounds = [compound_name.strip()] if compound_name.strip() else extract_all_compounds(question)
        resolved_primary = compounds[0] if compounds else ""
        endpoints = list(router_dict.get("proposed_effects") or [])
        targets_pathways = list(router_dict.get("targets_pathways") or [])
        excipients = list(router_dict.get("excipients") or [])
        proposed_mod = router_dict.get("proposed_modification")
        focused = workflow == WORKFLOW_A and intent_type in FOCUSED_LOOKUPS
        research_query = router_dict.get("research_query") or (route_query(question).research_query if focused else {})
        factual_query = lookup_query(research_query) if focused else ""

        selected = self._select_sources(question, intent_type, workflow)
        use_pm = "pubmed" in selected
        use_epmc = "europepmc" in selected

        raw_records: list[SourceRecord] = []
        source_status: dict[str, str] = {}
        adapter_errors: dict[str, str] = {}
        provider_timings: list[dict[str, Any]] = []
        compounds_map: dict[str, dict[str, Any]] = {}
        toxicity_contexts: list[ToxicityContext] = []
        primary_compound_data: dict[str, Any] = {"found": False, "compound_name": resolved_primary}
        primary_dailymed_data: dict[str, Any] = {"label_status": "SKIPPED", "drug_name": resolved_primary}

        issued_literature_queries: set[str] = set()
        on_activity = getattr(self.research_agent, "on_activity", None)

        def fetch_literature_once(query: str, compound_label: str, *, tier: str) -> list[SourceRecord]:
            normalized_query = " ".join((query or "").casefold().split())
            if not normalized_query or normalized_query in issued_literature_queries:
                return []
            issued_literature_queries.add(normalized_query)
            if callable(on_activity):
                on_activity("searching PubMed and Europe PMC")
            return self._fetch_literature(
                query, compound_label, tier=tier, source_status=source_status,
                adapter_errors=adapter_errors, use_pubmed=use_pm,
                use_europepmc=use_epmc, provider_timings=provider_timings,
            )

        # TIER 2 (Identity) & Regulatory: Resolve every compound via PubChem + DailyMed
        for idx, comp in enumerate(compounds or ([resolved_primary] if resolved_primary else [])):
            comp_data = {"found": False, "compound_name": comp}
            dm_data = {"label_status": "SKIPPED", "drug_name": comp}

            if "pubchem" in selected:
                if callable(on_activity):
                    on_activity("checking PubChem")
                try:
                    comp_data = self._profile_call(
                        provider_timings, provider="pubchem", operation="compound_identity_lookup",
                        query=comp, callback=lambda: lookup_compound(comp),
                    )
                    if comp_data.get("found"):
                        source_status["pubchem"] = "AVAILABLE"
                        raw_records.extend(pubchem_to_source_records(comp_data))
                        if intent_type == INTENT_CLASS_LOOKUP and comp_data.get("atc_classification"):
                            raw_records.append(make_source_record(
                                provider="pubchem", compound_name=comp, pubchem_cid=comp_data.get("cid"),
                                source_url=str(comp_data.get("pubchem_url") or "") + "#section=ATC-Code",
                                title=f"PubChem ATC classification for {comp}",
                                content=" | ".join(comp_data["atc_classification"]),
                                metadata={"section": "atc_classification"}, evidence_tier="factual_reference"))
                    else:
                        source_status["pubchem"] = str(comp_data.get("status") or "NOT_FOUND").upper()
                except Exception as exc:
                    source_status["pubchem"] = "ERROR"
                    adapter_errors["pubchem"] = f"{type(exc).__name__}: {exc}"

            if "dailymed" in selected:
                if callable(on_activity):
                    on_activity("checking DailyMed")
                try:
                    dm_data = self._profile_call(
                        provider_timings, provider="dailymed", operation="drug_label_lookup",
                        query=comp, callback=lambda: get_drug_label(comp),
                    )
                    dm_status = dm_data.get("label_status", "NOT_FOUND")
                    if dm_status == "AVAILABLE" or "dailymed" not in source_status:
                        source_status["dailymed"] = dm_status
                    if dm_status == "AVAILABLE":
                        raw_records.extend(dailymed_to_source_records(dm_data))
                    elif dm_status == "ERROR":
                        adapter_errors["dailymed"] = dm_data.get("message", "DailyMed request failed")
                except Exception as exc:
                    source_status["dailymed"] = "ERROR"
                    adapter_errors["dailymed"] = f"{type(exc).__name__}: {exc}"
                    dm_data = {"label_status": "ERROR", "drug_name": comp, "message": adapter_errors["dailymed"]}

            toxicity_contexts.extend(extract_toxicity_contexts(comp, comp_data, dm_data))
            compounds_map[comp] = {"pubchem": comp_data, "dailymed": dm_data}
            if idx == 0:
                primary_compound_data = comp_data
                primary_dailymed_data = dm_data

        # Workflow A can request literature for a scoped factual question;
        # it never enters the hypothesis tiers or graph fallback.
        if use_pm or use_epmc:
            if workflow == WORKFLOW_A:
                if focused and factual_query:
                    raw_records.extend(fetch_literature_once(factual_query, resolved_primary, tier="factual_reference"))
                elif intent_type == "TOXICITY_LOOKUP" and resolved_primary:
                    raw_records.extend(fetch_literature_once(
                        f'"{resolved_primary}" AND (toxicity OR adverse OR safety)',
                        resolved_primary, tier="factual_reference",
                    ))
            else:
                direct_queries = self._build_direct_queries(question, compounds, endpoints, excipients, proposed_mod)
                for dq in direct_queries:
                    raw_records.extend(fetch_literature_once(
                        dq, resolved_primary or ", ".join(compounds), tier="direct_hypothesis",
                    ))

                if len(compounds) >= 2 or len([r for r in raw_records if r.provider in {"pubmed", "europepmc"}]) < 2:
                    for comp in compounds[:3]:
                        raw_records.extend(fetch_literature_once(
                            f'"{comp}"', comp, tier="individual_compound",
                        ))


        # FDA Inactive Ingredients Database adapter (formulation queries)
        if "fda_inactive" in selected:
            try:
                terms = [w for w in self._tokenize(question) if w not in {c.lower() for c in compounds}]
                terms.extend(excipients)
                terms.extend(c.lower() for c in compounds)
                iid_res = self._profile_call(
                    provider_timings, provider="fda_inactive", operation="inactive_ingredient_search",
                    query=" ".join(terms), callback=lambda: search_inactive_ingredients(terms),
                )
                source_status["fda_inactive"] = iid_res.get("status", "UNAVAILABLE")
                if iid_res.get("status") == "AVAILABLE":
                    raw_records.extend(fda_iid_to_source_records(iid_res, resolved_primary))
                elif iid_res.get("status") == "ERROR":
                    adapter_errors["fda_inactive"] = iid_res.get("message", "FDA IID unavailable")
            except Exception as exc:
                source_status["fda_inactive"] = "ERROR"
                adapter_errors["fda_inactive"] = type(exc).__name__

        # TIER 4: Evidence-Gap Controller & NetworkX Knowledge-Graph-Guided Fallback
        kg = self._kg_engine or KnowledgeGraphEngine(load_seed=True)
        examined_count = len(raw_records)
        if focused:
            raw_records = rank_lookup(raw_records, research_query)
        kg.ingest_source_records(raw_records, compounds)
        if focused:
            pre_cov = EvidenceCoverage()
        else:
            pre_ranked = self._rank_records(self._deduplicate(raw_records), question, compounds, endpoints, proposed_mod, workflow)
            pre_cov = self._evaluate_coverage(pre_ranked, compounds, endpoints, proposed_mod, graph_fallback_triggered=False)

        graph_paths: list[list[str]] = []
        graph_edges = []
        kg_triggered = False
        if (self.enable_kg_fallback and workflow != WORKFLOW_A and (use_pm or use_epmc)
                and pre_cov.sufficiency_status != "SUFFICIENT"):
            kg_queries, graph_paths, graph_edges = kg.discover_fallback_queries(
                compounds,
                targets_pathways,
                proposed_modification=proposed_mod,
                endpoints=endpoints,
                max_queries=4,
            )
            if kg_queries:
                kg_triggered = True
                for kq in kg_queries:
                    kg_recs = fetch_literature_once(
                        kq,
                        resolved_primary or ", ".join(compounds),
                        tier="kg_guided",
                    )
                    raw_records.extend(kg_recs)
                    kg.ingest_source_records(kg_recs, compounds)

        # Similar-work discovery always follows the direct coverage decision and
        # any needed KG fallback. Its records enrich the package but never make
        # the earlier direct-evidence coverage assessment appear adequate.
        if workflow != WORKFLOW_A and (use_pm or use_epmc):
            related_terms = list(dict.fromkeys([*targets_pathways[:2], *endpoints[:4]]))
            if not related_terms:
                related_terms = [term for term in self._tokenize(question) if term not in {c.lower() for c in compounds}][:2]
            for term in related_terms:
                if not compounds and proposed_mod:
                    if "fluor" in proposed_mod.casefold():
                        modification_query = '("fluorination" OR "fluorinated" OR "fluoro" OR "fluorine")'
                    else:
                        modification_query = f'("{proposed_mod}" OR "{proposed_mod}ated" OR "{proposed_mod}ation")'
                    raw_records.extend(fetch_literature_once(
                        f'{modification_query} AND "{term}"', "", tier="related_work",
                    ))
                for comp in compounds[:2]:
                    raw_records.extend(fetch_literature_once(
                        f'"{comp}" AND "{term}"', comp, tier="related_work",
                    ))

        deduped = self._deduplicate(raw_records)
        all_ranked = deduped if focused else self._rank_records(deduped, question, compounds, endpoints, proposed_mod, workflow)
        # Filter out IRRELEVANT_EVIDENCE from downstream context
        filtered_ranked = [r for r in all_ranked if r.relevance_category != "IRRELEVANT_EVIDENCE"]
        ranked = filtered_ranked[:limit]
        # Preserve the coverage gate result computed before KG and similar-work
        # retrieval so secondary records cannot retroactively imply direct adequacy.
        final_cov = replace(pre_cov, graph_fallback_triggered=kg_triggered)
        if focused:
            matches = [r for r in ranked if r.metadata["lookup_role"] in {"interaction", "classification"}]
            final_cov = EvidenceCoverage(
                compounds_covered=list(compounds) if ranked else [],
                compounds_missing=[] if ranked else list(compounds),
                sufficiency_status="SUFFICIENT" if matches else "PARTIAL" if ranked else "INSUFFICIENT",
                requirement_status={intent_type: "PASSAGE_FOUND" if matches else "MISSING"},
                missing_information=[] if matches else ["No explicit passage for the requested relationship."],
                requirement_evidence=[{"evidence_id": r.record_id, "passage": r.metadata["lookup_passage"]} for r in matches],
                controller_version="factual_passage_v1")
        if workflow == WORKFLOW_A:
            kg_fallback_status = "SKIPPED_WORKFLOW_A"
        elif not self.enable_kg_fallback and pre_cov.sufficiency_status != "SUFFICIENT":
            kg_fallback_status = "DISABLED_BY_EXPERIMENT"
        elif not (use_pm or use_epmc) and pre_cov.sufficiency_status != "SUFFICIENT":
            kg_fallback_status = "SKIPPED_NO_LITERATURE_PROVIDER"
        elif kg_triggered:
            kg_fallback_status = "TRIGGERED"
        elif pre_cov.sufficiency_status == "SUFFICIENT":
            kg_fallback_status = "NOT_NEEDED"
        else:
            kg_fallback_status = "NO_GRAPH_QUERY"

        if run_id:
            ranked = [replace(record, run_id=run_id) for record in ranked]
            deduped = [replace(record, run_id=run_id) for record in deduped]
            toxicity_contexts = [replace(item, run_id=run_id) for item in toxicity_contexts]
            graph_edges = [replace(edge, run_id=run_id) for edge in graph_edges]
            for _, _, edge_data in kg.graph.edges(data=True):
                edge_data["run_id"] = run_id
            for name, bundle in compounds_map.items():
                bundle["run_id"] = run_id
                bundle["pubchem_source_ids"] = [
                    record.record_id for record in deduped
                    if record.provider == "pubchem" and record.compound_name.lower() == name.lower()
                ]
                bundle["dailymed_source_ids"] = [
                    record.record_id for record in deduped
                    if record.provider == "dailymed" and record.compound_name.lower() == name.lower()
                ]

        # Link only compounds whose names/known synonyms occur in each study.
        # Co-occurrence alone is labeled "mentioned"; experimental roles require
        # explicit language in the retrieved title/abstract.
        study_compounds: list[StudyCompoundLink] = []
        study_identity_cache = {
            name.lower(): (name, (bundle or {}).get("pubchem", {}) or {})
            for name, bundle in compounds_map.items()
        }
        if workflow != WORKFLOW_A:
            # Extend study mapping with COSIN's common-drug vocabulary and the
            # curated KG. Resolve only names actually found in retrieved studies
            # and cap extra PubChem lookups to keep this stage bounded.
            for label in COMMON_KNOWN_DRUGS:
                if label.lower() not in study_identity_cache:
                    study_identity_cache[label.lower()] = (label, {})
            for canonical, aliases in KNOWN_SYNONYMS.items():
                for alias in aliases:
                    if alias.lower() not in study_identity_cache:
                        study_identity_cache[alias.lower()] = (alias, {})
            for node_data in kg.graph.nodes.values():
                if node_data.get("node_type") == "compound":
                    label = str(node_data.get("label") or "").strip()
                    if label and label.lower() not in study_identity_cache:
                        study_identity_cache[label.lower()] = (label, {})
        extra_identity_lookups = 0
        attempted_identity_lookups: set[str] = set()
        for record in ranked:
            study_text = f"{record.title} {record.content}"
            for compound_key in list(study_identity_cache):
                compound, bundle = study_identity_cache[compound_key]
                aliases = [compound, *list(bundle.get("synonyms") or [])]
                matches = [match for alias in aliases if alias and len(str(alias)) >= 3
                           for match in re.finditer(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", study_text, re.I)]
                if not matches:
                    continue
                if (not bundle.get("found") and compound_key not in attempted_identity_lookups
                        and extra_identity_lookups < 8):
                    attempted_identity_lookups.add(compound_key)
                    try:
                        bundle = self._profile_call(
                            provider_timings, provider="pubchem", operation="study_identity_lookup",
                            query=compound, callback=lambda: lookup_compound(compound),
                        )
                        study_identity_cache[compound.lower()] = (compound, bundle)
                    except Exception:
                        bundle = {}
                    study_identity_cache[compound.lower()] = (compound, bundle)
                    extra_identity_lookups += 1
                excerpts = [study_text[max(0, match.start() - 120):min(len(study_text), match.end() + 120)] for match in matches[:5]]
                local_text = " ".join(excerpts)
                low = local_text.lower()
                if re.search(r"\b(tested|administered|treated|co[- ]administered)\b.{0,100}\b(together|combination|combined|concurrently)\b", low):
                    role = "tested_together"
                elif re.search(r"\b(separately|individual arms|monotherapy|single[- ]agent)\b", low):
                    role = "tested_separately"
                elif re.search(r"\b(comparator|control arm|compared with|versus|\bvs\.?\b)\b", low):
                    role = "comparator"
                else:
                    role = "mentioned"
                study_compounds.append(StudyCompoundLink(
                    run_id=run_id,
                    evidence_id=record.record_id,
                    compound_name=compound,
                    role=role,
                    resolution_status="resolved" if bundle.get("found") else "unresolved",
                    pubchem_cid=bundle.get("cid"),
                    molecular_formula=bundle.get("molecular_formula"),
                    molecular_weight=bundle.get("molecular_weight"),
                    inchikey=bundle.get("inchikey"),
                    smiles=bundle.get("canonical_smiles"),
                    structure_source_url=bundle.get("pubchem_url"),
                    evidence_excerpt=" … ".join(excerpts)[:500],
                ))

        pkg = EvidencePackage(
            original_hypothesis=question,
            router_extraction=router_dict,
            compounds=compounds_map,
            direct_studies=[r for r in ranked if r.evidence_tier == "direct_hypothesis"],
            individual_compound_studies=[r for r in ranked if r.evidence_tier == "individual_compound"],
            related_studies=[r for r in ranked if r.evidence_tier == "related_work"],
            kg_guided_studies=[r for r in ranked if r.evidence_tier == "kg_guided"],
            graph_paths=graph_paths,
            graph_edges=graph_edges,
            supporting_findings=[r for r in ranked if r.stance == "supporting"],
            contradicting_findings=[r for r in ranked if r.stance == "contradicting"],
            neutral_findings=[r for r in ranked if r.stance == "neutral"],
            toxicity_contexts=toxicity_contexts,
            relevance_rationale=[
                f"Prioritized {len(ranked)} records across {len(selected)} adapters; "
                f"direct_evidence_found={final_cov.direct_evidence_found}, kg_fallback_triggered={kg_triggered}."
            ],
            coverage=final_cov,
            source_status=source_status,
            adapter_errors=adapter_errors,
            retrieved_at=datetime.now(timezone.utc).isoformat(),
            run_id=run_id,
            study_compounds=study_compounds,
            kg_fallback_status=kg_fallback_status,
            retrieval_plan={"intent": intent_type, "literature_query": factual_query,
                            "selected_sources": selected, "source_records_examined": examined_count}
            if focused else {},
        )

        result = RetrievalResult(
            question=question,
            compound_name=resolved_primary,
            workflow=workflow,
            intent_type=intent_type,
            selected_sources=selected,
            source_records=ranked,
            compound_data=primary_compound_data,
            dailymed_data=primary_dailymed_data,
            source_status=source_status,
            adapter_errors=adapter_errors,
            provider_timings=provider_timings,
            evidence_package=pkg,
            graph_data=kg.to_dict(),
        )
        self._last_retrieval = result
        return result

    def search(
        self,
        question: str,
        top_k: int | None = None,
        *,
        compound_name: str = "",
        intent_type: str = "",
        workflow: str = "B",
    ) -> list[dict[str, Any]]:
        result = self.retrieve(
            question,
            compound_name=compound_name,
            intent_type=intent_type,
            workflow=workflow,
            top_k=top_k,
        )
        evidence: list[dict[str, Any]] = []
        for idx, rec in enumerate(result.source_records, start=1):
            title = rec.title or rec.provider
            evidence.append(
                {
                    "evidence_id": rec.record_id,
                    "chunk_id": rec.record_id,
                    "rank": idx,
                    "source": title,
                    "source_title": title,
                    "source_id": rec.record_id,
                    "provider": rec.provider,
                    "source_url": rec.source_url,
                    "section": rec.metadata.get("section", rec.provider.upper()),
                    "page": None,
                    "text": rec.content,
                    "content": rec.content,
                    "compound_name": rec.compound_name,
                    "pmid": rec.pmid,
                    "pmc_id": rec.pmc_id,
                    "pubchem_cid": rec.pubchem_cid,
                    "spl_setid": rec.spl_setid,
                    "retrieved_at": rec.retrieved_at,
                    "content_hash": rec.content_hash,
                    "relevance_score": rec.relevance_score,
                    "evidence_tier": rec.evidence_tier,
                    "evidence_directness": rec.evidence_directness,
                    "relevance_category": rec.relevance_category,
                    "stance": rec.stance,
                    "experimental_model": rec.experimental_model,
                    "abstract_available": rec.metadata.get("abstract_available"),
                }
            )
        return evidence

    def assess_evidence(self, question: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
        if not evidence:
            return {
                "status": "INSUFFICIENT_EVIDENCE",
                "reason": "No supporting records retrieved from external scientific sources.",
                "evidence_count": 0,
            }
        providers = sorted({str(item.get("provider", "unknown")) for item in evidence})
        assessment = {
            "status": "RETRIEVAL_RELEVANT_REVIEW_REQUIRED",
            "reason": f"Retrieved {len(evidence)} ranked source record(s) from {', '.join(providers)}.",
            "evidence_count": len(evidence),
            "providers": providers,
        }
        package = getattr(self._last_retrieval, "evidence_package", None)
        if package is not None:
            coverage = package.coverage
            assessment["coverage_status"] = coverage.sufficiency_status
            assessment["coverage_controller"] = coverage.controller_version or "legacy"
            if coverage.controller_version == "factual_passage_v1" and coverage.sufficiency_status != "SUFFICIENT":
                assessment.update(status="INSUFFICIENT_EVIDENCE", reason="No explicit source passage answered the requested relationship.")
        return assessment
