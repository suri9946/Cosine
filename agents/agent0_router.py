"""Agent 0 — Deterministic Rule-Based Intent Detection and Query Router.

Routes simple factual and chemical lookups to Workflow A (Research Assistant,
without Ollama) and scientific hypotheses, formulation changes, mechanism,
safety, or ambiguous queries to Workflow B (Research Investigation).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

WORKFLOW_A = "A"  # Research Assistant (fast factual/chemical lookup, no Ollama)
WORKFLOW_B = "B"  # Research Investigation (full multi-agent verification)

INTENT_COMPOUND_LOOKUP = "COMPOUND_LOOKUP"
INTENT_GENERAL_EDUCATION = "GENERAL_EDUCATION"
INTENT_MECHANISM_QUERY = "MECHANISM_QUERY"
INTENT_HYPOTHESIS_TEST = "HYPOTHESIS_TEST"
INTENT_FORMULATION_CHANGE = "FORMULATION_CHANGE"
INTENT_SAFETY_QUERY = "SAFETY_QUERY"
INTENT_AMBIGUOUS = "AMBIGUOUS"

HYPOTHESIS_CUES = (
    "hypothesis", "propose", "proposed", "modify", "modification", "substitut",
    "fluorin", "methylat", "esterif", "prodrug", "analog", "analogue", "derivative",
    "improves", "enhances", "increases", "decreases", "reduces", "prevents",
    "could ", "would ", "might ", "whether ", "compared to", "versus", "vs.",
    "better than", "more potent", "less toxic", "synerg", "antagon", "causes ",
    "induces ", "blocks ", "inhibits ",
)

FORMULATION_CUES = (
    "formulation", "excipient", "inactive ingredient", "tablet", "capsule",
    "suspension", "emulsion", "bioavailability", "solubility", "dissolution",
    "stabilizer", "binder", "coating", "sustained release", "extended release",
    "liposom", "nanoparticle", "ph ", "buffer", "salt form",
)

MECHANISM_CUES = (
    "mechanism of action", "mechanism of", "how does ", "how do ", "pathway", "receptor",
    "enzyme", "cox-1", "cox-2", "cyp", "pharmacokinetic", "pharmacodynamic",
    "metabolis", "metaboliz", "binding", "target", "signaling",
)

SAFETY_CUES = (
    "toxicity", "hepatotox", "nephrotox", "overdose", "adverse", "side effect",
    "contraindicat", "warning", "black box", "teratogen", "carcinogen",
    "lethal", "ld50", "interaction", "liver damage", "kidney damage",
)

LOOKUP_PATTERNS = (
    r"^\s*what\s+is\s+(?:the\s+)?(?:molecular\s+formula(?:\s+and\s+(?:basic\s+)?structure)?|formula|molecular\s+weight|smiles|iupac|structure|cid)\s+of\s+",
    r"^\s*what\s+does\s+.+?\s+look\s+like\s*\??\s*$",
    r"^\s*(?:show|display|give|find|get)\s+(?:me\s+)?(?:the\s+)?(?:2d\s+)?(?:structure|formula|properties|smiles|summary|label)\s+(?:of|for)\s+",
    r"^\s*what\s+is\s+[a-z0-9\-\s]{2,40}\??\s*$",
    r"^\s*describe\s+[a-z0-9\-\s]{2,40}\??\s*$",
    r"^\s*explain\s+(?:the\s+)?(?:chemistry|properties|basics|metabolism)\s+of\s+",
)

NON_COMPOUND_WORDS = {
    "what", "is", "the", "of", "for", "a", "an", "and", "or", "in", "on", "to",
    "with", "does", "do", "how", "why", "when", "where", "which", "who",
    "molecular", "formula", "structure", "chemical", "properties", "property",
    "weight", "smiles", "iupac", "2d", "3d", "show", "me", "give", "find",
    "explain", "describe", "tell", "about", "look", "like", "drug", "compound",
    "medication", "medicine", "active", "inactive", "ingredients", "ingredient",
    "mechanism", "action", "metabolism", "toxicity", "overdose", "safety",
    "formulation", "hypothesis", "adding", "group", "improves", "reduces",
    "increases", "decreases", "causes", "liver", "damage", "activity",
    "anti", "inflammatory", "pain", "reliever", "are", "there", "can", "could",
    "this", "that", "it", "its", "primary", "basic", "summary", "label",
    "question", "topic", "absent", "outcomes", "something", "interesting",
}

COMMON_KNOWN_DRUGS = {
    "paracetamol", "acetaminophen", "aspirin", "ibuprofen", "metformin",
    "naproxen", "diclofenac", "atorvastatin", "omeprazole", "amoxicillin",
    "ciprofloxacin", "warfarin", "insulin", "morphine", "codeine", "caffeine",
    "dopamine", "serotonin", "epinephrine", "lidocaine", "fluoxetine",
    "loratadine", "cetirizine", "losartan", "lisinopril", "amlodipine",
    "sildenafil", "dexamethasone", "prednisone", "azithromycin", "tylenol",
    "advil", "motrin", "tamoxifen", "cisplatin", "doxorubicin", "imatinib",
    "remdesivir", "paclitaxel", "furosemide", "gabapentin", "sertraline",
}


@dataclass(frozen=True)
class RouterResult:
    """Structured output from Agent 0 rule-based intent detection."""

    original_query: str
    compound_name: str
    intent_type: str
    workflow: str
    confidence: float
    is_ambiguous: bool
    ambiguity_reason: str | None
    routing_rationale: str


def extract_compound_name(query: str) -> str:
    """Extract the most likely drug/compound name from a query using deterministic rules."""
    text = (query or "").strip()
    if not text:
        return ""

    lowered = text.lower()
    for drug in sorted(COMMON_KNOWN_DRUGS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(drug)}\b", lowered):
            return drug

    # Pattern-based extraction for novel/unlisted compounds: "... of <compound>"
    of_match = re.search(
        r"\b(?:of|for|in|about)\s+([A-Za-z][A-Za-z0-9\-]{2,35})(?:\s*\?|\s|$|[,.])",
        text,
        flags=re.IGNORECASE,
    )
    if of_match:
        candidate = of_match.group(1).strip("?.,;: ").lower()
        if candidate not in NON_COMPOUND_WORDS:
            return candidate

    # "What is <compound>?"
    what_is = re.match(r"^\s*what\s+is\s+([A-Za-z][A-Za-z0-9\-]{2,35})\s*\??\s*$", text, flags=re.IGNORECASE)
    if what_is:
        candidate = what_is.group(1).strip().lower()
        if candidate not in NON_COMPOUND_WORDS:
            return candidate

    # Fallback: first non-stopword capitalized or alphanumeric chemical token
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,35}", text)
    for token in tokens:
        low = token.lower()
        if low not in NON_COMPOUND_WORDS:
            return low
    return ""


def route_query(query: str, confidence_threshold: float | None = None) -> RouterResult:
    """Deterministically classify a query and route to Workflow A or Workflow B."""
    threshold = (
        confidence_threshold
        if confidence_threshold is not None
        else float(os.getenv("ROUTER_CONFIDENCE_THRESHOLD", "0.5"))
    )
    raw = (query or "").strip()
    lowered = raw.lower()
    compound = extract_compound_name(raw)

    if not raw:
        return RouterResult(
            original_query=raw,
            compound_name="",
            intent_type=INTENT_AMBIGUOUS,
            workflow=WORKFLOW_B,
            confidence=0.0,
            is_ambiguous=True,
            ambiguity_reason="Empty query provided.",
            routing_rationale="Empty or unclear input defaults safely to Workflow B.",
        )

    has_hypothesis = any(cue in lowered for cue in HYPOTHESIS_CUES)
    has_formulation = any(cue in lowered for cue in FORMULATION_CUES)
    has_mechanism = any(cue in lowered for cue in MECHANISM_CUES)
    has_safety = any(cue in lowered for cue in SAFETY_CUES)
    matches_lookup = any(re.search(pat, lowered) for pat in LOOKUP_PATTERNS)

    # Clear hypothesis or formulation modification -> Workflow B
    if has_formulation:
        return RouterResult(
            original_query=raw,
            compound_name=compound,
            intent_type=INTENT_FORMULATION_CHANGE,
            workflow=WORKFLOW_B,
            confidence=0.90 if compound else 0.70,
            is_ambiguous=not bool(compound),
            ambiguity_reason=None if compound else "Formulation query detected without a clear active compound name.",
            routing_rationale="Formulation/excipient signals detected; routed to Workflow B investigation.",
        )

    if has_hypothesis and not matches_lookup:
        return RouterResult(
            original_query=raw,
            compound_name=compound,
            intent_type=INTENT_HYPOTHESIS_TEST,
            workflow=WORKFLOW_B,
            confidence=0.90 if compound else 0.70,
            is_ambiguous=not bool(compound),
            ambiguity_reason=None if compound else "Hypothesis detected without a clear compound name.",
            routing_rationale="Scientific hypothesis/comparative claim cues detected; routed to Workflow B.",
        )

    if has_safety:
        return RouterResult(
            original_query=raw,
            compound_name=compound,
            intent_type=INTENT_SAFETY_QUERY,
            workflow=WORKFLOW_B,
            confidence=0.88 if compound else 0.65,
            is_ambiguous=not bool(compound),
            ambiguity_reason=None if compound else "Safety query detected without a clear compound name.",
            routing_rationale="Safety/toxicity cues detected; routed to Workflow B verification.",
        )

    if has_mechanism:
        # "Explain its metabolism" or "Explain the metabolism of paracetamol" -> Workflow A if explicitly educational,
        # whereas mechanistic claims / "how does X inhibit Y" -> Workflow B.
        if re.search(r"^\s*explain\s+(?:the\s+)?metabolism\s+of\s+", lowered) and not has_hypothesis:
            return RouterResult(
                original_query=raw,
                compound_name=compound,
                intent_type=INTENT_GENERAL_EDUCATION,
                workflow=WORKFLOW_A if compound else WORKFLOW_B,
                confidence=0.80 if compound else 0.45,
                is_ambiguous=not bool(compound),
                ambiguity_reason=None if compound else "Compound name could not be identified.",
                routing_rationale="Educational metabolism lookup routed to Workflow A (Research Assistant).",
            )
        return RouterResult(
            original_query=raw,
            compound_name=compound,
            intent_type=INTENT_MECHANISM_QUERY,
            workflow=WORKFLOW_B,
            confidence=0.85 if compound else 0.60,
            is_ambiguous=not bool(compound),
            ambiguity_reason=None if compound else "Mechanism query detected without a clear compound name.",
            routing_rationale="Mechanism/pharmacology investigation routed to Workflow B.",
        )

    # Mixed signals: looks like a lookup phrasing but also contains hypothesis cues -> Ambiguous -> Workflow B
    if matches_lookup and has_hypothesis:
        return RouterResult(
            original_query=raw,
            compound_name=compound,
            intent_type=INTENT_AMBIGUOUS,
            workflow=WORKFLOW_B,
            confidence=0.45,
            is_ambiguous=True,
            ambiguity_reason="Query contains both factual lookup phrasing and hypothesis/causal cues.",
            routing_rationale="Ambiguous query routed conservatively to Workflow B to avoid skipping verification.",
        )

    # Clear factual/chemical lookup with identified compound -> Workflow A
    if matches_lookup and compound:
        intent = INTENT_GENERAL_EDUCATION if "explain" in lowered or "describe" in lowered else INTENT_COMPOUND_LOOKUP
        return RouterResult(
            original_query=raw,
            compound_name=compound,
            intent_type=intent,
            workflow=WORKFLOW_A,
            confidence=0.92,
            is_ambiguous=False,
            ambiguity_reason=None,
            routing_rationale="Factual/chemical lookup with identified compound routed to Workflow A (no Ollama).",
        )

    # Short 1-3 word compound-only query (e.g., "aspirin") -> Workflow A
    words = raw.split()
    if len(words) <= 3 and compound and not has_hypothesis:
        return RouterResult(
            original_query=raw,
            compound_name=compound,
            intent_type=INTENT_COMPOUND_LOOKUP,
            workflow=WORKFLOW_A,
            confidence=0.85,
            is_ambiguous=False,
            ambiguity_reason=None,
            routing_rationale="Direct compound query routed to Workflow A (Research Assistant).",
        )

    # Anything else below threshold or unclear -> Ambiguous -> Workflow B
    confidence = 0.40 if compound else 0.25
    if confidence < threshold:
        return RouterResult(
            original_query=raw,
            compound_name=compound,
            intent_type=INTENT_AMBIGUOUS,
            workflow=WORKFLOW_B,
            confidence=confidence,
            is_ambiguous=True,
            ambiguity_reason=(
                "Query intent is ambiguous or open-ended."
                if compound
                else "Could not identify a clear compound name or lookup intent."
            ),
            routing_rationale="Low-confidence/ambiguous query routed conservatively to Workflow B.",
        )

    return RouterResult(
        original_query=raw,
        compound_name=compound,
        intent_type=INTENT_HYPOTHESIS_TEST,
        workflow=WORKFLOW_B,
        confidence=confidence,
        is_ambiguous=False,
        ambiguity_reason=None,
        routing_rationale="Routed to Workflow B investigation.",
    )
