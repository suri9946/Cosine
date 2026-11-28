"""Agent 1 — Multi-Source Retrieval Orchestrator for COSIN.

Replaces the legacy paracetamol-only local corpus with a live, drug-agnostic
retrieval orchestrator featuring:
  1. Intent-driven source selection
  2. Uniform source adapters (PubChem, DailyMed, PubMed/Europe PMC via Agent 3, FDA IID)
  3. Normalization into SourceRecord
  4. Deduplication (PMID, PMC ID, content hash, provider+title)
  5. Relevance ranking
  6. Full provenance & per-adapter failure handling
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from agents.agent0_router import (
    FORMULATION_CUES,
    INTENT_FORMULATION_CHANGE,
    WORKFLOW_A,
    extract_compound_name,
)
from agents.literature_verification_agent import LiteratureVerificationAgent
from agents.retrieval.dailymed_connector import dailymed_to_source_records, get_drug_label
from agents.retrieval.fda_inactive_ingredients import (
    fda_iid_to_source_records,
    search_inactive_ingredients,
)
from agents.retrieval.pubchem_connector import lookup_compound, pubchem_to_source_records
from agents.retrieval.source_record import SourceRecord, make_source_record

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 8

_TOKEN_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "what", "does",
    "how", "are", "was", "were", "into", "about", "using", "drug", "compound",
}


@dataclass(frozen=True)
class RetrievalResult:
    """Structured output from Agent 1 multi-source retrieval orchestrator."""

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


class KnowledgeAgent:
    """Multi-Source Retrieval Orchestrator (Agent 1)."""

    def __init__(
        self,
        *,
        literature_agent: LiteratureVerificationAgent | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        # Reuse existing Agent 3 instance/utilities; do not duplicate PubMed logic.
        self._literature_agent = literature_agent or LiteratureVerificationAgent(max_results_per_provider=5)
        self.top_k = top_k
        self._last_retrieval: RetrievalResult | None = None

    def load_documents(self) -> None:
        """No-op retained for backward compatibility; retrieval is live via APIs."""
        return None

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        tokens = re.findall(r"[a-z0-9]{3,}", (text or "").lower())
        return {t for t in tokens if t not in _TOKEN_STOP}

    @staticmethod
    def _select_sources(question: str, intent_type: str, workflow: str) -> list[str]:
        """Select appropriate source adapters based on workflow, intent, and query cues."""
        lowered = (question or "").lower()
        needs_fda_iid = (
            intent_type == INTENT_FORMULATION_CHANGE
            or any(cue in lowered for cue in FORMULATION_CUES)
        )
        if workflow == WORKFLOW_A:
            sources = ["pubchem", "dailymed"]
            if needs_fda_iid:
                sources.append("fda_inactive")
            return sources

        sources = ["pubchem", "dailymed", "pubmed", "europepmc"]
        if needs_fda_iid:
            sources.append("fda_inactive")
        return sources

    @staticmethod
    def _deduplicate(records: list[SourceRecord]) -> list[SourceRecord]:
        """Deduplicate normalized SourceRecords by canonical IDs and content hash."""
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

    def _rank_records(
        self,
        records: list[SourceRecord],
        question: str,
        compound_name: str,
        workflow: str,
    ) -> list[SourceRecord]:
        """Rank deduplicated SourceRecords by query overlap, compound match, and provider priority."""
        q_tokens = self._tokenize(question)
        comp_low = (compound_name or "").lower().strip()

        provider_weights = (
            {"pubchem": 1.4, "dailymed": 1.3, "fda_inactive": 1.1, "pubmed": 1.0, "europepmc": 1.0}
            if workflow == WORKFLOW_A
            else {"pubmed": 1.3, "europepmc": 1.3, "dailymed": 1.2, "pubchem": 1.15, "fda_inactive": 1.1}
        )

        scored: list[SourceRecord] = []
        for rec in records:
            text = f"{rec.title} {rec.content}".lower()
            r_tokens = self._tokenize(text)
            overlap = len(q_tokens & r_tokens) / max(len(q_tokens), 1) if q_tokens else 0.0
            compound_bonus = 0.35 if comp_low and comp_low in text else 0.0
            base_weight = provider_weights.get(rec.provider, 1.0)
            score = round(base_weight * (0.5 + overlap + compound_bonus), 4)
            scored.append(
                SourceRecord(
                    record_id=rec.record_id,
                    provider=rec.provider,
                    source_url=rec.source_url,
                    title=rec.title,
                    content=rec.content,
                    compound_name=rec.compound_name,
                    pmid=rec.pmid,
                    pmc_id=rec.pmc_id,
                    pubchem_cid=rec.pubchem_cid,
                    spl_setid=rec.spl_setid,
                    retrieved_at=rec.retrieved_at,
                    content_hash=rec.content_hash,
                    relevance_score=score,
                    metadata=rec.metadata,
                )
            )

        scored.sort(key=lambda r: r.relevance_score, reverse=True)
        return scored

    def _build_literature_query(self, question: str, compound_name: str, synonyms: list[str]) -> str:
        """Build a drug-specific literature search query for Agent 3 adapters."""
        comp = (compound_name or "").strip()
        aliases = [comp] if comp else []
        for syn in synonyms[:3]:
            s = str(syn).strip()
            if s and s.lower() not in {a.lower() for a in aliases} and len(s) <= 30 and s.isascii():
                aliases.append(s)

        q_words = [
            w for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", (question or "").lower())
            if w not in _TOKEN_STOP and (not comp or w != comp.lower())
        ]
        keywords = []
        for w in q_words:
            if w not in keywords:
                keywords.append(w)
            if len(keywords) >= 4:
                break

        if aliases and keywords:
            alias_expr = "(" + " OR ".join(f'"{a}"' for a in aliases) + ")"
            kw_expr = " AND ".join(f'"{k}"' for k in keywords)
            return f"{alias_expr} AND {kw_expr}"
        if aliases:
            return "(" + " OR ".join(f'"{a}"' for a in aliases) + ")"
        return " AND ".join(keywords) if keywords else question

    def retrieve(
        self,
        question: str,
        compound_name: str = "",
        *,
        intent_type: str = "",
        workflow: str = "B",
        top_k: int | None = None,
    ) -> RetrievalResult:
        """Orchestrate multi-source retrieval, normalization, deduplication, and ranking."""
        limit = top_k or self.top_k
        resolved_compound = (compound_name or extract_compound_name(question)).strip()
        selected = self._select_sources(question, intent_type, workflow)

        raw_records: list[SourceRecord] = []
        source_status: dict[str, str] = {}
        adapter_errors: dict[str, str] = {}
        compound_data: dict[str, Any] = {"found": False, "compound_name": resolved_compound}
        dailymed_data: dict[str, Any] = {"label_status": "SKIPPED", "drug_name": resolved_compound}

        # 1. PubChem adapter
        if "pubchem" in selected:
            try:
                compound_data = lookup_compound(resolved_compound)
                if compound_data.get("found"):
                    source_status["pubchem"] = "AVAILABLE"
                    raw_records.extend(pubchem_to_source_records(compound_data))
                else:
                    source_status["pubchem"] = "UNAVAILABLE"
            except Exception as exc:
                source_status["pubchem"] = "ERROR"
                adapter_errors["pubchem"] = f"{type(exc).__name__}: {exc}"

        # 2. DailyMed adapter (MVP required)
        if "dailymed" in selected:
            try:
                dailymed_data = get_drug_label(resolved_compound)
                dm_status = dailymed_data.get("label_status", "UNAVAILABLE")
                source_status["dailymed"] = dm_status
                if dm_status == "AVAILABLE":
                    raw_records.extend(dailymed_to_source_records(dailymed_data))
                elif dm_status == "ERROR":
                    adapter_errors["dailymed"] = dailymed_data.get("message", "DailyMed request failed")
            except Exception as exc:
                source_status["dailymed"] = "ERROR"
                adapter_errors["dailymed"] = f"{type(exc).__name__}: {exc}"
                dailymed_data = {
                    "label_status": "ERROR",
                    "drug_name": resolved_compound,
                    "message": adapter_errors["dailymed"],
                }

        # 3. PubMed & Europe PMC adapters (reusing existing Agent 3 search methods)
        if "pubmed" in selected or "europepmc" in selected:
            synonyms = list(compound_data.get("synonyms") or [])
            lit_query = self._build_literature_query(question, resolved_compound, synonyms)

            if "pubmed" in selected:
                try:
                    pm_records = self._literature_agent._search_pubmed(lit_query)
                    source_status["pubmed"] = "AVAILABLE" if pm_records else "UNAVAILABLE"
                    for rec in pm_records:
                        raw_records.append(
                            make_source_record(
                                provider="pubmed",
                                source_url=rec.source_url,
                                title=rec.title,
                                content=rec.abstract or f"{rec.title} ({rec.journal}, {rec.year}).",
                                compound_name=resolved_compound,
                                pmid=rec.pmid or None,
                                pmc_id=rec.pmcid or None,
                                metadata={"authors": rec.authors[:5], "year": rec.year, "journal": rec.journal},
                            )
                        )
                except Exception as exc:
                    source_status["pubmed"] = "ERROR"
                    adapter_errors["pubmed"] = type(exc).__name__

            if "europepmc" in selected:
                try:
                    epmc_records = self._literature_agent._search_europe_pmc(lit_query)
                    source_status["europepmc"] = "AVAILABLE" if epmc_records else "UNAVAILABLE"
                    for rec in epmc_records:
                        raw_records.append(
                            make_source_record(
                                provider="europepmc",
                                source_url=rec.source_url,
                                title=rec.title,
                                content=rec.abstract or f"{rec.title} ({rec.journal}, {rec.year}).",
                                compound_name=resolved_compound,
                                pmid=rec.pmid or None,
                                pmc_id=rec.pmcid or None,
                                metadata={"authors": rec.authors[:5], "year": rec.year, "journal": rec.journal, "doi": rec.doi},
                            )
                        )
                except Exception as exc:
                    source_status["europepmc"] = "ERROR"
                    adapter_errors["europepmc"] = type(exc).__name__

        # 4. FDA Inactive Ingredients Database adapter (formulation queries)
        if "fda_inactive" in selected:
            try:
                terms = [w for w in self._tokenize(question) if w != resolved_compound.lower()]
                if resolved_compound:
                    terms.append(resolved_compound.lower())
                iid_res = search_inactive_ingredients(terms)
                source_status["fda_inactive"] = iid_res.get("status", "UNAVAILABLE")
                if iid_res.get("status") == "AVAILABLE":
                    raw_records.extend(fda_iid_to_source_records(iid_res, resolved_compound))
                elif iid_res.get("status") == "ERROR":
                    adapter_errors["fda_inactive"] = iid_res.get("message", "FDA IID unavailable")
            except Exception as exc:
                source_status["fda_inactive"] = "ERROR"
                adapter_errors["fda_inactive"] = type(exc).__name__

        deduped = self._deduplicate(raw_records)
        ranked = self._rank_records(deduped, question, resolved_compound, workflow)[:limit]

        result = RetrievalResult(
            question=question,
            compound_name=resolved_compound,
            workflow=workflow,
            intent_type=intent_type,
            selected_sources=selected,
            source_records=ranked,
            compound_data=compound_data,
            dailymed_data=dailymed_data,
            source_status=source_status,
            adapter_errors=adapter_errors,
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
        """Retrieve ranked evidence passages formatted for downstream agents."""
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
                }
            )
        return evidence

    def assess_evidence(self, question: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
        """Assess whether retrieved live multi-source evidence is sufficient for downstream analysis."""
        if not evidence:
            return {
                "status": "INSUFFICIENT_EVIDENCE",
                "reason": "No supporting records retrieved from external scientific sources.",
                "evidence_count": 0,
            }
        providers = sorted({str(item.get("provider", "unknown")) for item in evidence})
        return {
            "status": "RETRIEVAL_RELEVANT_REVIEW_REQUIRED",
            "reason": f"Retrieved {len(evidence)} ranked source record(s) from {', '.join(providers)}.",
            "evidence_count": len(evidence),
            "providers": providers,
        }
