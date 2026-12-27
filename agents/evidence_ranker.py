"""Deterministic lexical re-ranking of retrieved evidence.

Agent 1's ordering previously scored a record by token overlap with the question plus fixed category and
provider weights. Overlap counts how many question words appear; it cannot tell a paper that is *about* the
question from one that merely mentions its words. TF-IDF cosine similarity weights rare, discriminative terms
(``fluorination``, ``thromboxane``) far above common ones (``study``, ``patients``), which orders candidates
much closer to topical relevance.

This module only ever reorders candidates *within* a relevance category. It never changes a record's
relevance category, stance, or any approval gate — those remain the coverage controller's decisions.

It is offline, needs no model download and no API key, and uses scikit-learn, which is already a pinned
dependency. If scikit-learn is unavailable or the input is too small to vectorize, every score is 0.0, which
leaves the caller's existing ordering untouched.
"""

from __future__ import annotations

import re
from typing import Iterable, Mapping, Sequence

RANKER_VERSION = "agent1_lexical_reranker_v1"

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9\-]{2,}")


def _normalize(text: str) -> str:
    return " ".join(_WORD.findall((text or "").casefold()))


def _query_document(question: str, focus_terms: Sequence[str] = ()) -> str:
    """The question, with Agent 0's focus terms repeated so they weigh more than incidental wording."""
    parts = [_normalize(question)]
    for term in focus_terms:
        normalized = _normalize(str(term))
        if normalized:
            parts.extend([normalized] * 3)
    return " ".join(part for part in parts if part)


def lexical_relevance(
    question: str,
    documents: Mapping[str, str],
    *,
    focus_terms: Sequence[str] = (),
) -> dict[str, float]:
    """Cosine similarity of each document to the question, in ``0.0..1.0``.

    ``documents`` maps a record id to its text (normally title plus abstract). Scores are rounded so repeated
    runs over identical input produce byte-identical ordering.
    """
    if not documents:
        return {}
    query = _query_document(question, focus_terms)
    normalized = {key: _normalize(text) for key, text in documents.items()}
    if not query or not any(normalized.values()):
        return {key: 0.0 for key in documents}
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except Exception:  # scikit-learn missing or broken: fall back to the caller's existing order
        return {key: 0.0 for key in documents}

    keys = list(normalized)
    corpus = [query, *(normalized[key] for key in keys)]
    try:
        matrix = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=1).fit_transform(corpus)
        similarities = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
    except ValueError:
        # Raised when the corpus holds no usable vocabulary (e.g. every document is stop words).
        return {key: 0.0 for key in keys}
    return {key: round(float(max(0.0, similarities[index])), 6) for index, key in enumerate(keys)}


def focus_terms_from_context(
    compounds: Iterable[str] = (),
    endpoints: Iterable[str] = (),
    modification: str | None = None,
) -> list[str]:
    """Agent 0's extracted entities, as the terms a relevant record ought to contain."""
    terms = [str(value) for value in (*compounds, *endpoints) if str(value).strip()]
    if modification and str(modification).strip():
        terms.append(str(modification))
    return terms
