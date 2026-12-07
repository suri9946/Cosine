"""Normalized data contracts for COSIN v3.0 retrieval, KG provenance, and evidence packages."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class SourceRecord:
    """Normalized provenance-aware evidence record across all retrieval adapters."""

    record_id: str
    provider: str           # "pubchem" | "pubmed" | "europepmc" | "dailymed" | "fda_inactive"
    source_url: str
    title: str
    content: str
    compound_name: str
    run_id: str = ""
    pmid: str | None = None
    pmc_id: str | None = None
    pubchem_cid: int | None = None
    spl_setid: str | None = None
    retrieved_at: str = ""
    content_hash: str = ""
    relevance_score: float = 0.0
    evidence_tier: str = "individual_compound"  # direct_hypothesis | individual_compound | related_work | kg_guided
    evidence_directness: str = "unknown"        # direct_experimental | indirect_mechanistic | computational | regulatory | unknown
    relevance_category: str = "INDIRECT_MECHANISTIC_EVIDENCE"  # EXACT_DIRECT_EVIDENCE | CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE | INDIRECT_MECHANISTIC_EVIDENCE | COMPOUND_MENTION_ONLY | IRRELEVANT_EVIDENCE
    stance: str = "neutral"                     # supporting | contradicting | neutral
    experimental_model: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToxicityContext:
    """Preserved experimental/regulatory toxicity context without invented scores."""

    compound_name: str
    dose: str = "Not specified"
    exposure: str = "Not specified"
    route: str = "Not specified"
    species: str = "Not specified"
    duration: str = "Not specified"
    endpoint: str = "Not specified"
    finding: str = ""
    source_id: str = ""
    source_url: str = ""
    run_id: str = ""


@dataclass(frozen=True)
class GraphEdge:
    """Provenance-locked biological or chemical relationship edge."""

    subject: str
    subject_type: str
    relation: str
    object: str
    object_type: str
    source_id: str
    source_url: str
    evidence_passage: str = ""
    experimental_model: str = "Not specified"
    species: str = "Not specified"
    evidence_type: str = "indirect_mechanistic"  # direct_experimental | indirect_mechanistic | computational | curated_structural | contradictory | unverified
    verification_status: str = "unverified"       # verified | unverified | disputed
    run_id: str = ""


@dataclass(frozen=True)
class EvidenceCoverage:
    """Output of Agent 1's Evidence-Gap Controller."""

    compounds_covered: list[str] = field(default_factory=list)
    compounds_missing: list[str] = field(default_factory=list)
    direct_evidence_found: bool = False
    endpoints_covered: list[str] = field(default_factory=list)
    experimental_models_present: bool = False
    supporting_count: int = 0
    contradicting_count: int = 0
    graph_fallback_triggered: bool = False
    missing_information: list[str] = field(default_factory=list)
    sufficiency_status: str = "INSUFFICIENT"  # SUFFICIENT | PARTIAL | INSUFFICIENT


@dataclass(frozen=True)
class EvidencePackage:
    """Complete structured evidence package passed from Agent 1 to Agents 2, 3, and 4."""

    original_hypothesis: str
    router_extraction: dict[str, Any]
    compounds: dict[str, dict[str, Any]]
    direct_studies: list[SourceRecord] = field(default_factory=list)
    individual_compound_studies: list[SourceRecord] = field(default_factory=list)
    related_studies: list[SourceRecord] = field(default_factory=list)
    kg_guided_studies: list[SourceRecord] = field(default_factory=list)
    graph_paths: list[list[str]] = field(default_factory=list)
    graph_edges: list[GraphEdge] = field(default_factory=list)
    supporting_findings: list[SourceRecord] = field(default_factory=list)
    contradicting_findings: list[SourceRecord] = field(default_factory=list)
    neutral_findings: list[SourceRecord] = field(default_factory=list)
    toxicity_contexts: list[ToxicityContext] = field(default_factory=list)
    relevance_rationale: list[str] = field(default_factory=list)
    coverage: EvidenceCoverage = field(default_factory=EvidenceCoverage)
    source_status: dict[str, str] = field(default_factory=dict)
    adapter_errors: dict[str, str] = field(default_factory=dict)
    retrieved_at: str = ""
    run_id: str = ""
    study_compounds: list["StudyCompoundLink"] = field(default_factory=list)


@dataclass(frozen=True)
class StudyCompoundLink:
    """Run-scoped link between a study and an explicitly identified chemical."""

    run_id: str
    evidence_id: str
    compound_name: str
    role: str  # tested_together | tested_separately | comparator | mentioned | unclear
    resolution_status: str  # resolved | ambiguous | unresolved
    pubchem_cid: int | None = None
    inchikey: str | None = None
    smiles: str | None = None
    structure_png_b64: str | None = None
    structure_source_url: str | None = None
    evidence_excerpt: str = ""


def compute_content_hash(text: str) -> str:
    """Return SHA-256 hex digest of normalized content."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def make_source_record(
    *,
    provider: str,
    source_url: str,
    title: str,
    content: str,
    compound_name: str,
    pmid: str | None = None,
    pmc_id: str | None = None,
    pubchem_cid: int | None = None,
    spl_setid: str | None = None,
    relevance_score: float = 0.0,
    evidence_tier: str = "individual_compound",
    evidence_directness: str = "unknown",
    relevance_category: str = "INDIRECT_MECHANISTIC_EVIDENCE",
    stance: str = "neutral",
    experimental_model: str = "",
    metadata: dict[str, Any] | None = None,
    max_content_chars: int = 1200,
) -> SourceRecord:
    """Create a normalized SourceRecord with UUID, timestamp, and SHA-256 hash."""
    cleaned = " ".join((content or "").split())
    if max_content_chars > 0 and len(cleaned) > max_content_chars:
        cleaned = cleaned[: max_content_chars - 3].rstrip() + "..."
    return SourceRecord(
        record_id=str(uuid.uuid4()),
        provider=provider.strip().lower(),
        source_url=(source_url or "").strip(),
        title=(title or "").strip(),
        content=cleaned,
        compound_name=(compound_name or "").strip(),
        pmid=pmid,
        pmc_id=pmc_id,
        pubchem_cid=pubchem_cid,
        spl_setid=spl_setid,
        retrieved_at=datetime.now(timezone.utc).isoformat(),
        content_hash=compute_content_hash(cleaned),
        relevance_score=float(relevance_score),
        evidence_tier=evidence_tier,
        evidence_directness=evidence_directness,
        relevance_category=relevance_category,
        stance=stance,
        experimental_model=experimental_model,
        metadata=dict(metadata or {}),
    )
