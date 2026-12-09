"""Agent 0 — Deterministic Rule-Based Query Understanding & Routing (v3.0).

Extracts all compounds, synonyms, parent/modification pairs, excipients,
proposed biological effects, targets/pathways, experimental context, and
requested outputs without invoking an LLM.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

WORKFLOW_A = "A"  # Research Assistant (factual/chemical/toxicity lookup, no Ollama)
WORKFLOW_B = "B"  # Research Investigation (full multi-agent verification)
ROUTER_VERSION = "agent0_deterministic_router_v3"

INTENT_COMPOUND_LOOKUP = "COMPOUND_LOOKUP"
INTENT_TOXICITY_LOOKUP = "TOXICITY_LOOKUP"
INTENT_GENERAL_EDUCATION = "GENERAL_EDUCATION"
INTENT_MECHANISM_QUERY = "MECHANISM_QUERY"
INTENT_COMPOUND_COMPARISON = "COMPOUND_COMPARISON"
INTENT_DRUG_COMBINATION = "DRUG_COMBINATION"
INTENT_HYPOTHESIS_TEST = "HYPOTHESIS_TEST"
INTENT_CHEMICAL_MODIFICATION = "CHEMICAL_MODIFICATION"
INTENT_FORMULATION_CHANGE = "FORMULATION_CHANGE"
INTENT_SAFETY_QUERY = "SAFETY_QUERY"
INTENT_AMBIGUOUS = "AMBIGUOUS"

HYPOTHESIS_CUES = (
    "hypothesis", "propose", "proposed", "modify", "modification", "substitut",
    "fluorin", "methylat", "esterif", "prodrug", "analog", "analogue", "derivative",
    "improves", "enhances", "increases", "decreases", "reduces", "prevents",
    "demonstrate", "could ", "would ", "might ", "whether ", "better than",
    "more potent", "less toxic", "synerg", "antagon", "produces ", "causes ",
    "induces ", "blocks ", "inhibits ",
)

COMBINATION_CUES = (
    "combined with", "combination with", "co-administer", "coadminister",
    "co-treatment", "concurrently with", "together with", "plus ",
)

COMPARISON_CUES = (
    "compare ", "compared with", "compared to", "versus", " vs ", " vs.",
    "difference between", "differences between",
)

FORMULATION_CUES = (
    "formulation", "excipient", "inactive ingredient", "tablet", "capsule",
    "suspension", "emulsion", "bioavailability", "solubility", "dissolution",
    "stabilizer", "binder", "coating", "sustained release", "extended release",
    "liposom", "nanoparticle", "salt form",
)

MECHANISM_CUES = (
    "mechanism of action", "mechanism of", "how does ", "how do ", "pathway",
    "receptor", "enzyme", "cox-1", "cox-2", "cyp", "pharmacokinetic",
    "pharmacodynamic", "metabolis", "metaboliz", "binding", "target", "signaling",
)

TOXICITY_LOOKUP_PATTERNS = (
    r"^\s*what\s+(?:is|are)\s+(?:the\s+)?(?:known\s+)?(?:toxicity|adverse\s+effects?|side\s+effects?|toxic\s+effects?|safety\s+profile|warnings?)\s+(?:information\s+)?(?:available\s+)?(?:for|of)\s+",
    r"^\s*(?:show|list|summarize|describe)\s+(?:the\s+)?(?:toxicity|adverse\s+effects?|side\s+effects?|safety\s+information)\s+(?:for|of)\s+",
)

SAFETY_CUES = (
    "toxicity", "hepatotox", "nephrotox", "overdose", "adverse", "side effect",
    "contraindicat", "warning", "black box", "teratogen", "carcinogen",
    "lethal", "ld50", "interaction", "liver damage", "kidney damage",
)

LOOKUP_PATTERNS = (
    r"^\s*what\s+is\s+(?:the\s+)?(?:molecular\s+formula(?:\s+and\s+(?:basic\s+)?structure)?|formula|molecular\s+weight|smiles|inchikey|iupac|structure|cid|pharmacological\s+properties|chemical\s+properties)\s+of\s+",
    r"^\s*what\s+are\s+(?:the\s+)?(?:pharmacological|chemical)\s+properties\s+of\s+",
    r"^\s*what\s+does\s+.+?\s+look\s+like\s*\??\s*$",
    r"^\s*(?:show|display|give|find|get)\s+(?:me\s+)?(?:the\s+)?(?:2d\s+)?(?:structure|formula|properties|smiles|summary|label)\s+(?:of|for)\s+",
    r"^\s*what\s+is\s+[a-z0-9\-\s]{2,40}\??\s*$",
    r"^\s*describe\s+[a-z0-9\-\s]{2,40}\??\s*$",
    r"^\s*explain\s+(?:the\s+)?(?:chemistry|properties|basics|metabolism)\s+of\s+",
)

NON_COMPOUND_WORDS = {
    "what", "is", "the", "of", "for", "a", "an", "and", "or", "in", "on", "to",
    "with", "does", "do", "how", "why", "when", "where", "which", "who",
    "molecular", "formula", "structure", "structures", "chemical", "properties",
    "property", "weight", "smiles", "iupac", "inchikey", "2d", "3d", "show",
    "me", "give", "find", "explain", "describe", "tell", "about", "look", "like",
    "drug", "drugs", "compound", "compounds", "medication", "medicine", "active",
    "inactive", "ingredients", "ingredient", "mechanism", "action", "metabolism",
    "toxicity", "overdose", "safety", "formulation", "hypothesis", "adding",
    "group", "improves", "improved", "reduces", "increases", "decreases",
    "causes", "liver", "damage", "activity", "anti", "inflammatory", "pain",
    "reliever", "are", "there", "can", "could", "this", "that", "it", "its",
    "primary", "basic", "summary", "label", "question", "topic", "absent",
    "outcomes", "something", "interesting", "compare", "compared", "versus",
    "demonstrate", "between", "available", "known", "adverse", "effects",
    "effect", "information", "particular", "two", "work", "combined", "produces",
    "pharmacological", "experimental", "results", "whether", "clinical",
    "molecule", "molecules", "fluorine", "fluorination", "fluorinated",
    "metabolic", "stability", "binding", "affinity", "pharmacokinetic",
    "pharmacokinetics", "properties", "property", "introduce", "introducing",
    "incorporate", "incorporating", "substitute", "substituting", "replace",
    "replacing", "improve", "improving", "benefit", "benefits", "effect",
    "effects", "clinical", "outcome", "outcomes", "research", "scientific",
}

COMMON_KNOWN_DRUGS = {
    "paracetamol", "acetaminophen", "aspirin", "triflusal", "ibuprofen",
    "metformin", "naproxen", "diclofenac", "atorvastatin", "omeprazole",
    "amoxicillin", "ciprofloxacin", "warfarin", "insulin", "morphine",
    "codeine", "caffeine", "dopamine", "serotonin", "epinephrine", "lidocaine",
    "fluoxetine", "loratadine", "cetirizine", "losartan", "lisinopril",
    "amlodipine", "sildenafil", "dexamethasone", "prednisone", "azithromycin",
    "tylenol", "advil", "motrin", "tamoxifen", "cisplatin", "doxorubicin",
    "imatinib", "remdesivir", "paclitaxel", "furosemide", "gabapentin",
    "sertraline", "clopidogrel", "celecoxib", "indomethacin", "curcumin",
    "resveratrol", "quercetin", "statin", "baclofen",
}

KNOWN_SYNONYMS: dict[str, list[str]] = {
    "paracetamol": ["acetaminophen", "apap"],
    "acetaminophen": ["paracetamol", "apap"],
    "aspirin": ["acetylsalicylic acid", "asa"],
    "ibuprofen": ["advil", "motrin"],
    "metformin": ["glucophage"],
    "triflusal": ["2-acetyloxy-4-(trifluoromethyl)benzoic acid"],
}

EFFECT_KEYWORDS = (
    "anti-inflammatory activity", "anti-inflammatory", "analgesic", "antipyretic",
    "metabolic stability", "binding affinity", "pharmacokinetic properties", "pharmacokinetics",
    "dissolution", "bioavailability", "stability", "solubility", "hepatotoxicity",
    "nephrotoxicity", "cardiotoxicity", "platelet aggregation", "antiplatelet",
    "glucose absorption", "pain relief", "toxicity", "efficacy",
)

TARGET_PATHWAY_KEYWORDS = (
    "cox-1", "cox-2", "cyclooxygenase", "nf-kb", "nf-kappab", "ampk",
    "cyp2e1", "cyp3a4", "cyp2c9", "prostaglandin", "thromboxane",
    "napqi", "glutathione", "ugt", "sult", "pgi2", "tnf-alpha",
)

EXPERIMENTAL_CONTEXT_KEYWORDS = (
    "in vitro", "in vivo", "clinical trial", "randomized", "mice", "mouse",
    "rat", "rats", "human", "hepatocyte", "overdose", "oral", "intravenous",
    "dose", "ic50", "ec50", "ld50", "cell line",
)


@dataclass(frozen=True)
class RouterResult:
    """Structured output from Agent 0 deterministic query understanding."""

    original_query: str
    compound_name: str
    intent_type: str
    workflow: str
    confidence: float
    is_ambiguous: bool
    ambiguity_reason: str | None
    routing_rationale: str
    compounds: list[str] = field(default_factory=list)
    compound_synonyms: dict[str, list[str]] = field(default_factory=dict)
    parent_compound: str | None = None
    proposed_modification: str | None = None
    modification_position: str | None = None
    comparator: str | None = None
    structure_resolution_status: str = "resolved"  # resolved | unresolved_underspecified
    excipients: list[str] = field(default_factory=list)
    proposed_effects: list[str] = field(default_factory=list)
    targets_pathways: list[str] = field(default_factory=list)
    experimental_context: list[str] = field(default_factory=list)
    requested_outputs: list[str] = field(default_factory=list)
    comparison_requested: bool = False
    combination_requested: bool = False


def extract_all_compounds(query: str) -> list[str]:
    """Extract explicit compound entities without guessing from arbitrary query words."""
    text = (query or "").strip()
    if not text:
        return []

    lowered = text.lower()
    found_positions: list[tuple[int, str]] = []

    for drug in sorted(COMMON_KNOWN_DRUGS, key=len, reverse=True):
        m = re.search(rf"\b{re.escape(drug)}\b", lowered)
        if m:
            found_positions.append((m.start(), drug))

    # Explicit two-entity constructions can contain compounds outside the small
    # built-in drug vocabulary. Ordinary prose is not itself an entity cue.
    for pat in (
        r"\b(?:compare|between|with)\s+([A-Za-z][A-Za-z0-9\-]{2,35})\s+and\s+([A-Za-z][A-Za-z0-9\-]{2,35})\b",
        r"\b([A-Za-z][A-Za-z0-9\-]{2,35})\s+combined\s+with\s+([A-Za-z][A-Za-z0-9\-]{2,35})\b",
    ):
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            for idx in (1, 2):
                cand = m.group(idx).strip("?.,;: ").lower()
                if cand not in NON_COMPOUND_WORDS and all(cand != d for _, d in found_positions):
                    found_positions.append((m.start(idx), cand))

    if not found_positions:
        of_match = re.search(
            r"\b(?:of|for|about)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9\-]{2,35})(?:\s*\?|\s|$|[,.])",
            text,
            flags=re.IGNORECASE,
        )
        if of_match:
            cand = of_match.group(1).strip("?.,;: ").lower()
            if cand not in NON_COMPOUND_WORDS:
                found_positions.append((of_match.start(1), cand))

    if not found_positions:
        what_is = re.match(r"^\s*what\s+is\s+([A-Za-z][A-Za-z0-9\-]{2,35})\s*\??\s*$", text, flags=re.IGNORECASE)
        if what_is:
            cand = what_is.group(1).strip().lower()
            if cand not in NON_COMPOUND_WORDS:
                found_positions.append((what_is.start(1), cand))

    found_positions.sort(key=lambda item: item[0])
    ordered: list[str] = []
    for _, name in found_positions:
        if name not in ordered:
            ordered.append(name)
    return ordered


def extract_compound_name(query: str) -> str:
    """Return the primary compound name from a query (backward-compatible helper)."""
    compounds = extract_all_compounds(query)
    return compounds[0] if compounds else ""


def _extract_modification_pair(text: str, compounds: list[str]) -> tuple[str | None, str | None, str | None]:
    m = re.search(
        r"\b(?:adding|introducing|incorporating|substituting|replacing)\s+(?:a\s+|an\s+|the\s+)?"
        r"([A-Za-z][A-Za-z0-9-]*(?:\s+[A-Za-z][A-Za-z0-9-]*){0,2}?)\s+"
        r"(?:group\s+)?(?:to|into|onto)\s+(?:(?:a|an|the)\s+)?([A-Za-z][A-Za-z0-9-]{2,35})\b",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        mod = m.group(1).strip().lower()
        target = m.group(2).strip().lower()
        parent = target if target not in NON_COMPOUND_WORDS else (compounds[0] if compounds else None)
        pos_m = re.search(r"\b(\d+-|ortho-|meta-|para-|c-?\d+|position\s+\d+)\b", text, flags=re.IGNORECASE)
        position = pos_m.group(1).lower() if pos_m else "unspecified"
        return parent, mod, position
    return None, None, None


def _extract_excipients(text: str) -> list[str]:
    found: list[str] = []
    m = re.search(
        r"\badding\s+(?:ingredient\s+)?([A-Za-z0-9\-\s]{2,30}?)\s+to\s+(?:a\s+|an\s+)?[A-Za-z0-9\-\s]*formulation\b",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        cand = m.group(1).strip().lower()
        if cand and cand not in found:
            found.append(cand)
    for common_exc in ("mannitol", "lactose", "microcrystalline cellulose", "pvp", "peg", "magnesium stearate", "cyclodextrin", "hpmc"):
        if common_exc in text.lower() and common_exc not in found:
            found.append(common_exc)
    return found


def _extract_requested_outputs(lowered: str, comparison: bool) -> list[str]:
    outputs: list[str] = []
    if any(k in lowered for k in ("structure", "2d", "smiles", "look like")):
        outputs.append("molecular structures")
    if any(k in lowered for k in ("formula", "molecular weight", "properties", "inchikey")):
        outputs.append("chemical properties")
    if any(k in lowered for k in ("toxicity", "adverse", "side effect", "safety")):
        outputs.append("toxicity and safety context")
    if comparison:
        outputs.append("experimental comparison")
    if any(k in lowered for k in ("activity", "efficacy", "dissolution", "effect")):
        outputs.append("experimental outcomes")
    return outputs or ["scientific evidence summary"]


def route_query(query: str, confidence_threshold: float | None = None) -> RouterResult:
    """Deterministically extract entities/intent and route to Workflow A or Workflow B."""
    threshold = (
        confidence_threshold
        if confidence_threshold is not None
        else float(os.getenv("ROUTER_CONFIDENCE_THRESHOLD", "0.5"))
    )
    raw = (query or "").strip()
    lowered = raw.lower()
    compounds = extract_all_compounds(raw)
    has_comparison = any(cue in lowered for cue in COMPARISON_CUES)
    parent_comp, proposed_mod, mod_position = _extract_modification_pair(raw, compounds)
    if parent_comp and parent_comp not in compounds:
        compounds.append(parent_comp)
    primary = compounds[0] if compounds else ""
    synonyms = {c: list(KNOWN_SYNONYMS.get(c, [])) for c in compounds if c in KNOWN_SYNONYMS}
    comparator = parent_comp if (parent_comp and proposed_mod) else (compounds[0] if has_comparison and len(compounds) >= 2 else None)
    struct_status = (
        "unresolved_underspecified"
        if (proposed_mod and (not parent_comp or not mod_position or mod_position == "unspecified"))
        else "resolved"
    )
    excipients = _extract_excipients(raw)
    matched_effects = [eff for eff in EFFECT_KEYWORDS if eff in lowered]
    proposed_effects = [
        effect for effect in matched_effects
        if not any(effect != other and effect in other for other in matched_effects)
    ]
    targets_pathways = [tp for tp in TARGET_PATHWAY_KEYWORDS if tp in lowered]
    exp_context = [ec for ec in EXPERIMENTAL_CONTEXT_KEYWORDS if ec in lowered]

    has_combination = any(cue in lowered for cue in COMBINATION_CUES)
    has_hypothesis = any(cue in lowered for cue in HYPOTHESIS_CUES)
    has_formulation = any(cue in lowered for cue in FORMULATION_CUES)
    has_mechanism = any(cue in lowered for cue in MECHANISM_CUES)
    has_safety = any(cue in lowered for cue in SAFETY_CUES)
    matches_tox_lookup = any(re.search(pat, lowered) for pat in TOXICITY_LOOKUP_PATTERNS)
    matches_lookup = any(re.search(pat, lowered) for pat in LOOKUP_PATTERNS)
    requested_outputs = _extract_requested_outputs(lowered, has_comparison)

    common_meta = dict(
        original_query=raw,
        compound_name=primary,
        compounds=compounds,
        compound_synonyms=synonyms,
        parent_compound=parent_comp,
        proposed_modification=proposed_mod,
        modification_position=mod_position,
        comparator=comparator,
        structure_resolution_status=struct_status,
        excipients=excipients,
        proposed_effects=proposed_effects,
        targets_pathways=targets_pathways,
        experimental_context=exp_context,
        requested_outputs=requested_outputs,
        comparison_requested=has_comparison,
        combination_requested=has_combination,
    )

    if not raw:
        return RouterResult(
            intent_type=INTENT_AMBIGUOUS,
            workflow=WORKFLOW_B,
            confidence=0.0,
            is_ambiguous=True,
            ambiguity_reason="Empty query provided.",
            routing_rationale="Empty or unclear input defaults safely to Workflow B.",
            **common_meta,
        )

    # 1. Drug combination hypothesis -> Workflow B
    if has_combination and (len(compounds) >= 2 or has_hypothesis):
        return RouterResult(
            intent_type=INTENT_DRUG_COMBINATION,
            workflow=WORKFLOW_B,
            confidence=0.92 if len(compounds) >= 2 else 0.72,
            is_ambiguous=len(compounds) < 2,
            ambiguity_reason=None if len(compounds) >= 2 else "Combination query did not resolve two distinct compounds.",
            routing_rationale="Multi-compound combination query routed to Workflow B investigation.",
            **common_meta,
        )

    # 2. Formulation modification -> Workflow B
    if has_formulation:
        return RouterResult(
            intent_type=INTENT_FORMULATION_CHANGE,
            workflow=WORKFLOW_B,
            confidence=0.90 if primary else 0.70,
            is_ambiguous=not bool(primary),
            ambiguity_reason=None if primary else "Formulation query detected without a clear active compound name.",
            routing_rationale="Formulation/excipient signals detected; routed to Workflow B investigation.",
            **common_meta,
        )

    # 3. Chemical modification hypothesis -> Workflow B
    if proposed_mod:
        return RouterResult(
            intent_type=INTENT_CHEMICAL_MODIFICATION,
            workflow=WORKFLOW_B,
            confidence=0.92 if parent_comp else 0.72,
            is_ambiguous=not bool(parent_comp),
            ambiguity_reason=None if parent_comp else "Chemical modification detected, but no specific parent compound was named.",
            routing_rationale=(
                "Chemical modification hypothesis detected; routed to Workflow B investigation."
                if parent_comp else
                "Chemical modification hypothesis detected without a named parent; routed to Workflow B without resolving a structure."
            ),
            **common_meta,
        )

    # 4. Compound comparison: chemical-property comparison -> Workflow A, experimental/activity comparison -> Workflow B
    if has_comparison and len(compounds) >= 2:
        pure_chem_compare = (
            "chemical properties" in lowered or "molecular" in lowered
        ) and not has_hypothesis and not proposed_effects
        return RouterResult(
            intent_type=INTENT_COMPOUND_COMPARISON,
            workflow=WORKFLOW_A if pure_chem_compare else WORKFLOW_B,
            confidence=0.90,
            is_ambiguous=False,
            ambiguity_reason=None,
            routing_rationale=(
                "Chemical-property comparison routed to Workflow A (Research Assistant)."
                if pure_chem_compare
                else "Experimental/activity compound comparison routed to Workflow B investigation."
            ),
            **common_meta,
        )

    # 5. Factual toxicity/adverse-effect lookup -> Workflow A (unless phrased as causal/uninvestigated hypothesis)
    if matches_tox_lookup and primary and not has_hypothesis:
        return RouterResult(
            intent_type=INTENT_TOXICITY_LOOKUP,
            workflow=WORKFLOW_A,
            confidence=0.88,
            is_ambiguous=False,
            ambiguity_reason=None,
            routing_rationale="Factual toxicity/adverse-effect lookup routed to Workflow A (no Ollama).",
            **common_meta,
        )

    # 6. General hypothesis -> Workflow B
    if has_hypothesis and not matches_lookup:
        return RouterResult(
            intent_type=INTENT_HYPOTHESIS_TEST,
            workflow=WORKFLOW_B,
            confidence=0.90 if primary else 0.70,
            is_ambiguous=not bool(primary),
            ambiguity_reason=None if primary else "Hypothesis detected without a clear compound name.",
            routing_rationale="Scientific hypothesis/comparative claim cues detected; routed to Workflow B.",
            **common_meta,
        )

    # 7. Safety hypothesis / overdose mechanism -> Workflow B
    if has_safety:
        return RouterResult(
            intent_type=INTENT_SAFETY_QUERY,
            workflow=WORKFLOW_B,
            confidence=0.88 if primary else 0.65,
            is_ambiguous=not bool(primary),
            ambiguity_reason=None if primary else "Safety query detected without a clear compound name.",
            routing_rationale="Safety/toxicity investigation cues detected; routed to Workflow B.",
            **common_meta,
        )

    # 8. Mechanism query -> Workflow A for simple "how does X work" / "explain metabolism of X" if lookup-style, else B
    if has_mechanism:
        if re.search(r"^\s*explain\s+(?:the\s+)?metabolism\s+of\s+", lowered) and not has_hypothesis:
            return RouterResult(
                intent_type=INTENT_GENERAL_EDUCATION,
                workflow=WORKFLOW_A if primary else WORKFLOW_B,
                confidence=0.80 if primary else 0.45,
                is_ambiguous=not bool(primary),
                ambiguity_reason=None if primary else "Compound name could not be identified.",
                routing_rationale="Educational metabolism lookup routed to Workflow A (Research Assistant).",
                **common_meta,
            )
        return RouterResult(
            intent_type=INTENT_MECHANISM_QUERY,
            workflow=WORKFLOW_B,
            confidence=0.85 if primary else 0.60,
            is_ambiguous=not bool(primary),
            ambiguity_reason=None if primary else "Mechanism query detected without a clear compound name.",
            routing_rationale="Mechanism/pharmacology investigation routed to Workflow B.",
            **common_meta,
        )

    # 9. Mixed lookup + hypothesis cues -> Ambiguous -> Workflow B
    if matches_lookup and has_hypothesis:
        return RouterResult(
            intent_type=INTENT_AMBIGUOUS,
            workflow=WORKFLOW_B,
            confidence=0.45,
            is_ambiguous=True,
            ambiguity_reason="Query contains both factual lookup phrasing and hypothesis/causal cues.",
            routing_rationale="Ambiguous query routed conservatively to Workflow B.",
            **common_meta,
        )

    # 10. Clear factual/chemical lookup -> Workflow A
    if matches_lookup and primary:
        intent = INTENT_GENERAL_EDUCATION if ("explain" in lowered or "describe" in lowered) else INTENT_COMPOUND_LOOKUP
        return RouterResult(
            intent_type=intent,
            workflow=WORKFLOW_A,
            confidence=0.92,
            is_ambiguous=False,
            ambiguity_reason=None,
            routing_rationale="Factual/chemical lookup with identified compound routed to Workflow A (no Ollama).",
            **common_meta,
        )

    # 11. Short 1-3 word compound-only query -> Workflow A
    if len(raw.split()) <= 3 and primary and not has_hypothesis:
        return RouterResult(
            intent_type=INTENT_COMPOUND_LOOKUP,
            workflow=WORKFLOW_A,
            confidence=0.85,
            is_ambiguous=False,
            ambiguity_reason=None,
            routing_rationale="Direct compound query routed to Workflow A (Research Assistant).",
            **common_meta,
        )

    # 12. Low confidence / unclear -> Ambiguous -> Workflow B
    confidence = 0.40 if primary else 0.25
    if confidence < threshold:
        return RouterResult(
            intent_type=INTENT_AMBIGUOUS,
            workflow=WORKFLOW_B,
            confidence=confidence,
            is_ambiguous=True,
            ambiguity_reason=(
                "Query intent is ambiguous or open-ended."
                if primary
                else "Could not identify a clear compound name or lookup intent."
            ),
            routing_rationale="Low-confidence/ambiguous query routed conservatively to Workflow B.",
            **common_meta,
        )

    return RouterResult(
        intent_type=INTENT_HYPOTHESIS_TEST,
        workflow=WORKFLOW_B,
        confidence=confidence,
        is_ambiguous=False,
        ambiguity_reason=None,
        routing_rationale="Routed to Workflow B investigation.",
        **common_meta,
    )
