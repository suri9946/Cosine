"""Normalized data contracts for COSIN v3.0 retrieval, KG provenance, and evidence packages."""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping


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
    doi: str | None = None
    publication_date: str | None = None
    original_source_id: str = ""
    document_location: str = ""
    retrieval_agent: str = "agent1"
    claim_ids: list[str] = field(default_factory=list)
    species: str = ""
    study_type: str = ""


@dataclass(frozen=True)
class EvidenceReference:
    """Canonical, run-scoped citation representation shared by Agent 1 and Agent 3."""

    evidence_id: str
    run_id: str
    provider: str
    original_source_id: str
    source_identifiers: dict[str, str] = field(default_factory=dict)
    source_title: str = ""
    source_url: str = ""
    publication_date: str | None = None
    text: str = ""
    document_location: str = ""
    retrieval_agent: str = ""
    claim_ids: list[str] = field(default_factory=list)
    evidence_tier: str = ""
    evidence_directness: str = ""
    relevance_category: str = ""
    stance: str = "neutral"
    experimental_model: str = ""
    species: str = ""
    study_type: str = ""
    provenance: list[str] = field(default_factory=list)


def _get(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, Mapping) else getattr(value, key, default)


def canonical_evidence_reference(
    record: Any,
    *,
    retrieval_agent: str | None = None,
    run_id: str | None = None,
    claim_ids: list[str] | None = None,
) -> EvidenceReference:
    """Normalize SourceRecord/LiteratureRecord/mapping inputs without inventing missing values."""
    metadata = _get(record, "metadata", {}) or {}
    if not isinstance(metadata, Mapping):
        metadata = {}
    evidence_id = str(_get(record, "evidence_id", "") or _get(record, "record_id", "") or "")
    provider = str(_get(record, "provider", "") or "").strip().lower()
    pmid = str(_get(record, "pmid", "") or "")
    pmcid = str(_get(record, "pmc_id", "") or _get(record, "pmcid", "") or "")
    doi = str(_get(record, "doi", "") or "")
    cid = _get(record, "pubchem_cid", None)
    setid = str(_get(record, "spl_setid", "") or "")
    identifiers = {
        key: value for key, value in {
            "pmid": pmid, "pmcid": pmcid, "doi": doi,
            "pubchem_cid": str(cid) if cid is not None else "",
            "spl_setid": setid,
        }.items() if value
    }
    source_id = str(_get(record, "original_source_id", "") or _get(record, "source_id", "") or "")
    if not source_id:
        source_id = next(iter(identifiers.values()), evidence_id)
    text = str(_get(record, "content", "") or _get(record, "text", "") or _get(record, "abstract", "") or "")
    record_run = str(run_id or _get(record, "run_id", "") or "")
    record_claim_ids = claim_ids if claim_ids is not None else (_get(record, "claim_ids", []) or [])
    provenance = _get(record, "provenance", []) or []
    if isinstance(provenance, str):
        provenance = [provenance]
    elif not isinstance(provenance, (list, tuple)):
        provenance = []
    retrieval_path = str(_get(record, "retrieval_path", "") or "")
    retrieval_agent_value = str(retrieval_agent or _get(record, "retrieval_agent", "") or ("agent3" if _get(record, "abstract", None) is not None else "agent1"))
    provenance_values = [str(item) for item in provenance]
    if retrieval_path:
        provenance_values.append(retrieval_path)
    return EvidenceReference(
        evidence_id=evidence_id,
        run_id=record_run,
        provider=provider,
        original_source_id=source_id,
        source_identifiers=identifiers,
        source_title=str(_get(record, "title", "") or _get(record, "source_title", "") or ""),
        source_url=str(_get(record, "source_url", "") or ""),
        publication_date=str(
            _get(record, "publication_date", "") or metadata.get("published_date")
            or _get(record, "year", "") or ""
        ) or None,
        text=text,
        document_location=str(_get(record, "document_location", "") or metadata.get("section", "") or ""),
        retrieval_agent=retrieval_agent_value,
        claim_ids=[str(item) for item in record_claim_ids],
        evidence_tier=str(_get(record, "evidence_tier", "") or ""),
        evidence_directness=str(_get(record, "evidence_directness", "") or ""),
        relevance_category=str(_get(record, "relevance_category", "") or ""),
        stance=str(_get(record, "stance", "neutral") or "neutral"),
        experimental_model=str(_get(record, "experimental_model", "") or ""),
        species=str(_get(record, "species", "") or ""),
        study_type=str(_get(record, "study_type", "") or metadata.get("study_type", "") or ""),
        provenance=sorted(set(provenance_values)),
    )


def canonical_evidence_dict(record: Any, **kwargs: Any) -> dict[str, Any]:
    """Return the canonical evidence shape as a plain dict for prompts and JSON audits."""
    from dataclasses import asdict

    return asdict(canonical_evidence_reference(record, **kwargs))


def evidence_reference_from_dict(payload: Mapping[str, Any]) -> EvidenceReference:
    """Deserialize and validate the canonical evidence reference shape."""
    if not isinstance(payload, Mapping):
        raise TypeError("canonical evidence reference must be a mapping")
    evidence_id = str(payload.get("evidence_id", "") or "")
    run_id = str(payload.get("run_id", "") or "")
    if not evidence_id or not run_id:
        raise ValueError("canonical evidence reference requires evidence_id and run_id")
    identifiers = payload.get("source_identifiers", {}) or {}
    if not isinstance(identifiers, Mapping):
        raise TypeError("source_identifiers must be a mapping")
    claim_ids = payload.get("claim_ids", []) or []
    provenance = payload.get("provenance", []) or []
    if not isinstance(claim_ids, (list, tuple)) or not isinstance(provenance, (list, tuple)):
        raise TypeError("claim_ids and provenance must be lists")
    return EvidenceReference(
        evidence_id=evidence_id,
        run_id=run_id,
        provider=str(payload.get("provider", "") or ""),
        original_source_id=str(payload.get("original_source_id", "") or ""),
        source_identifiers={str(k): str(v) for k, v in identifiers.items()},
        source_title=str(payload.get("source_title", "") or ""),
        source_url=str(payload.get("source_url", "") or ""),
        publication_date=str(payload.get("publication_date")) if payload.get("publication_date") is not None else None,
        text=str(payload.get("text", "") or ""),
        document_location=str(payload.get("document_location", "") or ""),
        retrieval_agent=str(payload.get("retrieval_agent", "") or ""),
        claim_ids=[str(item) for item in claim_ids],
        evidence_tier=str(payload.get("evidence_tier", "") or ""),
        evidence_directness=str(payload.get("evidence_directness", "") or ""),
        relevance_category=str(payload.get("relevance_category", "") or ""),
        stance=str(payload.get("stance", "neutral") or "neutral"),
        experimental_model=str(payload.get("experimental_model", "") or ""),
        species=str(payload.get("species", "") or ""),
        study_type=str(payload.get("study_type", "") or ""),
        provenance=[str(item) for item in provenance],
    )


def make_run_scoped_evidence_id(run_id: str, provider_source_id: str) -> str:
    """Build a deterministic Agent 3 evidence ID scoped to one run."""
    digest = hashlib.sha256((provider_source_id or "").encode("utf-8")).hexdigest()[:20]
    return f"{run_id}:agent3:{digest}"


@dataclass(frozen=True)
class ToxicityContext:
    """Preserved label or hazard context; study conditions stay unspecified unless sourced."""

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
    context_type: str = "REGULATORY_HAZARD"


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
    # Deterministic coverage-controller detail (empty for the legacy retrieval path).
    requirement_status: dict[str, str] = field(default_factory=dict)
    # Per-record scoped assessment for relation-sensitive requirements. Presence
    # of keywords in a document is not itself evidence that a study reported it.
    requirement_evidence: list[dict[str, Any]] = field(default_factory=list)
    source_quality: str = "NOT_ASSESSED"
    controller_version: str = ""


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
    kg_fallback_status: str = "NOT_EVALUATED"
    # --- Agent 1 tool-using retrieval trace (never given to Agent 2) -----------
    retrieval_mode: str = "LEGACY_DETERMINISTIC"  # CHEMLLM_TOOL_LOOP | DETERMINISTIC_FALLBACK | LEGACY_DETERMINISTIC
    retrieval_plan: dict[str, Any] = field(default_factory=dict)
    tool_call_history: list[dict[str, Any]] = field(default_factory=list)
    agent1_model: dict[str, Any] = field(default_factory=dict)
    contradictions: list[dict[str, Any]] = field(default_factory=list)
    missing_evidence: list[str] = field(default_factory=list)
    provider_failures: dict[str, str] = field(default_factory=dict)
    comparator_context: dict[str, dict[str, Any]] = field(default_factory=dict)
    frozen_digest: str = ""


@dataclass(frozen=True)
class StudyCompoundLink:
    """Run-scoped link between a study and an explicitly identified chemical."""

    run_id: str
    evidence_id: str
    compound_name: str
    role: str  # tested_together | tested_separately | comparator | mentioned | unclear
    resolution_status: str  # resolved | ambiguous | unresolved
    pubchem_cid: int | None = None
    molecular_formula: str | None = None
    molecular_weight: float | None = None
    inchikey: str | None = None
    smiles: str | None = None
    structure_png_b64: str | None = None
    structure_source_url: str | None = None
    evidence_excerpt: str = ""


_TRACE_FIELDS = ("retrieval_plan", "tool_call_history", "agent1_model")


def package_digest(package: "EvidencePackage") -> str:
    """SHA-256 over the canonical JSON of every package field except the digest itself."""
    import json
    from dataclasses import asdict, fields

    payload = {f.name: getattr(package, f.name) for f in fields(package) if f.name != "frozen_digest"}
    canonical = json.dumps(asdict_safe(payload), sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def asdict_safe(value: Any) -> Any:
    from dataclasses import asdict, is_dataclass

    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, dict):
        return {str(k): asdict_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [asdict_safe(v) for v in value]
    return value


def freeze_package(package: "EvidencePackage") -> "EvidencePackage":
    """Seal a package: stamp the integrity digest. Verify later with ``verify_frozen``."""
    from dataclasses import replace

    return replace(package, frozen_digest=package_digest(package))


def verify_frozen(package: "EvidencePackage") -> bool:
    return bool(package.frozen_digest) and package.frozen_digest == package_digest(package)


def package_for_interpretation(package: "EvidencePackage") -> "EvidencePackage":
    """Independent deep copy for Agent 2 with Agent 1's planning/tool history removed."""
    import copy
    from dataclasses import replace

    clone = copy.deepcopy(package)
    return replace(clone, retrieval_plan={}, tool_call_history=[], agent1_model={})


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
    doi: str | None = None,
    publication_date: str | None = None,
    original_source_id: str = "",
    document_location: str = "",
    retrieval_agent: str = "agent1",
    claim_ids: list[str] | None = None,
    species: str = "",
    study_type: str = "",
    run_id: str = "",
    max_content_chars: int = 1200,
) -> SourceRecord:
    """Create a normalized SourceRecord with UUID, timestamp, and SHA-256 hash."""
    cleaned = " ".join((content or "").split())
    original_available_text_length = len(cleaned)
    stored_text = cleaned
    if max_content_chars > 0 and len(cleaned) > max_content_chars:
        cleaned = cleaned[: max_content_chars - 3].rstrip() + "..."
    heading_pattern = re.compile(
        r"(?i)(?<![A-Za-z])(?P<label>BACKGROUND|INTRODUCTION|OBJECTIVE|OBJECTIVES|AIM|AIMS|PURPOSE|"
        r"METHODS?|RESULTS?|FINDINGS?|CONCLUSIONS?|DISCUSSION)\s*:"
    )
    def labels(text: str) -> list[str]:
        text = re.sub(
            r"(?is)<h[1-6][^>]*>\s*(BACKGROUND|INTRODUCTION|OBJECTIVES?|AIMS?|PURPOSE|METHODS?|RESULTS?|FINDINGS?|CONCLUSIONS?|DISCUSSION)\s*</h[1-6]>\s*",
            lambda match: match.group(1) + ": ", text,
        )
        return list(dict.fromkeys(match.group("label").upper() for match in heading_pattern.finditer(text)))
    source_labels = labels(stored_text)
    retained_labels = labels(cleaned)
    record_metadata = dict(metadata or {})
    record_metadata.update({
        "original_available_text_length": original_available_text_length,
        "stored_text_length": len(cleaned),
        "source_text_truncated": original_available_text_length > len(cleaned),
        "source_sections_available": source_labels,
        "stored_sections_retained": retained_labels,
        "results_available": any(label in {"RESULT", "RESULTS", "FINDING", "FINDINGS"} for label in source_labels),
        "conclusions_available": any(label in {"CONCLUSION", "CONCLUSIONS"} for label in source_labels),
        "results_retained": any(label in {"RESULT", "RESULTS", "FINDING", "FINDINGS"} for label in retained_labels),
        "conclusions_retained": any(label in {"CONCLUSION", "CONCLUSIONS"} for label in retained_labels),
    })
    return SourceRecord(
        record_id=str(uuid.uuid4()),
        provider=provider.strip().lower(),
        source_url=(source_url or "").strip(),
        title=(title or "").strip(),
        content=cleaned,
        compound_name=(compound_name or "").strip(),
        run_id=run_id,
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
        metadata=record_metadata,
        doi=doi,
        publication_date=publication_date,
        original_source_id=original_source_id,
        document_location=document_location,
        retrieval_agent=retrieval_agent,
        claim_ids=list(claim_ids or []),
        species=species,
        study_type=study_type,
    )
