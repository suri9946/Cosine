"""Normalized data contract for all COSIN external retrieval sources."""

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
    pmid: str | None = None
    pmc_id: str | None = None
    pubchem_cid: int | None = None
    spl_setid: str | None = None
    retrieved_at: str = ""
    content_hash: str = ""
    relevance_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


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
        metadata=dict(metadata or {}),
    )
