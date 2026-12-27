"""Agent 0 — deterministic scientific query understanding and routing (v4).

Agent 0 is an offline, rule-based interpreter.  It never calls a language model,
never makes a network request and never reads retrieved literature, graph nodes
or earlier runs.  Its product is a strictly validated, versioned
``ResearchQuery`` (schema ``cosin.research-query.v1``) in which every extracted
entity and important field carries the original-text span that supports it.

Principles enforced here and by ``ResearchQuery`` validation:

* only entities written in the query, or resolved through the verified synonym
  table, are extracted; unknown candidates are reported as unresolved;
* the user's own wording is preserved (``surface_form`` + span);
* a *proposed* modification is never treated as an experimentally verified
  compound, and no substitution position, structure or derivative identity is
  ever invented;
* additions are distinguished from substitutions/replacements/removals;
* negation and hypothesis direction are recorded rather than guessed.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, model_validator
from agents.retrieval.trial_focus import trial_focus

from agents.agent0_lexicon import (
    AMBIGUOUS_TERMS,
    CONTEXT_TERMS,
    DIRECTION_CUES,
    DRUG_CLASS_TERMS,
    DRUG_ENTRIES,
    ENDPOINT_TERMS,
    GENERIC_TARGET_WORDS,
    MODIFICATIONS,
    NEGATION_WINDOW,
    NON_COMPOUND_WORDS,
    SURFACE_TO_CANONICAL,
    TARGET_TERMS,
    ModificationSpec,
    verified_synonyms,
)

WORKFLOW_A = "A"  # Research Assistant (factual/chemical/toxicity lookup; no model call)
WORKFLOW_B = "B"  # Research Investigation (full multi-agent verification)
ROUTER_VERSION = "agent0_deterministic_router_v6"
RESEARCH_QUERY_SCHEMA = "cosin.research-query.v1"

INTENT_COMPOUND_LOOKUP = "COMPOUND_LOOKUP"
INTENT_TOXICITY_LOOKUP = "TOXICITY_LOOKUP"
INTENT_GENERAL_EDUCATION = "GENERAL_EDUCATION"
INTENT_TARGET_LOOKUP = "TARGET_LOOKUP"
INTENT_CLASS_LOOKUP = "DRUG_CLASS_LOOKUP"
INTENT_MECHANISM_QUERY = "MECHANISM_QUERY"
INTENT_COMPOUND_COMPARISON = "COMPOUND_COMPARISON"
INTENT_DRUG_COMBINATION = "DRUG_COMBINATION"
INTENT_HYPOTHESIS_TEST = "HYPOTHESIS_TEST"
INTENT_CHEMICAL_MODIFICATION = "CHEMICAL_MODIFICATION"
INTENT_FORMULATION_CHANGE = "FORMULATION_CHANGE"
INTENT_SAFETY_QUERY = "SAFETY_QUERY"
INTENT_AMBIGUOUS = "AMBIGUOUS"

_PURPOSE_BY_INTENT = {
    INTENT_COMPOUND_LOOKUP: "factual_lookup",
    INTENT_TOXICITY_LOOKUP: "toxicity_lookup",
    INTENT_GENERAL_EDUCATION: "factual_lookup",
    INTENT_TARGET_LOOKUP: "target_interaction_lookup",
    INTENT_CLASS_LOOKUP: "drug_class_lookup",
    INTENT_MECHANISM_QUERY: "mechanism_investigation",
    INTENT_COMPOUND_COMPARISON: "compound_comparison",
    INTENT_DRUG_COMBINATION: "combination_evaluation",
    INTENT_HYPOTHESIS_TEST: "hypothesis_verification",
    INTENT_CHEMICAL_MODIFICATION: "modification_hypothesis_verification",
    INTENT_FORMULATION_CHANGE: "formulation_evaluation",
    INTENT_SAFETY_QUERY: "safety_investigation",
    INTENT_AMBIGUOUS: "unspecified",
}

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

# One requested compound property. Combined below so that any list of them joined by commas or "and"
# ("formula and molecular weight", "formula, weight and SMILES") still reads as a single property lookup.
_PROPERTY_TERM = (
    r"(?:basic\s+)?(?:molecular\s+formula|chemical\s+formula|formula|molecular\s+weight|molar\s+mass|mol\.?\s*wt\.?|mw"
    r"|canonical\s+smiles|smiles|inchikey|inchi|iupac(?:\s+name)?|structure|cid|pubchem\s+cid"
    r"|pharmacological\s+properties|chemical\s+properties|physical\s+properties|properties)"
)
_PROPERTY_LIST = rf"{_PROPERTY_TERM}(?:\s*(?:,|and|&|/)\s*{_PROPERTY_TERM})*"

LOOKUP_PATTERNS = (
    rf"^\s*what\s+(?:is|are)\s+(?:the\s+)?{_PROPERTY_LIST}\s+(?:of|for)\s+",
    r"^\s*what\s+are\s+(?:the\s+)?(?:pharmacological|chemical)\s+properties\s+of\s+",
    r"^\s*what\s+does\s+.+?\s+look\s+like\s*\??\s*$",
    r"^\s*(?:show|display|give|find|get)\s+(?:me\s+)?(?:the\s+)?(?:2d\s+)?(?:structure|formula|properties|smiles|summary|label)\s+(?:of|for)\s+",
    r"^\s*what\s+is\s+[a-z0-9\-\s]{2,40}\??\s*$",
    r"^\s*describe\s+[a-z0-9\-\s]{2,40}\??\s*$",
    r"^\s*explain\s+(?:the\s+)?(?:chemistry|properties|basics|metabolism)\s+of\s+",
)

# ----------------------------------------------------------------------------
# Backward-compatible module vocabulary (derived from the closed lexicon).
# ----------------------------------------------------------------------------
KNOWN_SYNONYMS: dict[str, list[str]] = {}
for _surface in SURFACE_TO_CANONICAL:
    _others = verified_synonyms(_surface)
    if _others:
        KNOWN_SYNONYMS[_surface] = _others
COMMON_KNOWN_DRUGS: set[str] = set(SURFACE_TO_CANONICAL)
EFFECT_KEYWORDS = ENDPOINT_TERMS
TARGET_PATHWAY_KEYWORDS = TARGET_TERMS
EXPERIMENTAL_CONTEXT_KEYWORDS = CONTEXT_TERMS

# ----------------------------------------------------------------------------
# Compiled patterns (module import cost only; extraction is regex scanning).
# ----------------------------------------------------------------------------
_B = r"(?<![A-Za-z0-9])"
_E = r"(?![A-Za-z0-9])"


def _alt(terms: Any) -> str:
    return "|".join(re.escape(t) for t in sorted(set(terms), key=lambda t: (-len(t), t)))


_FUSED_PREFIX = r"(?:fluoro|chloro|bromo|iodo|methyl|hydroxy|nitro|amino|acetyl|deuterio)"
_DRUG_RE = re.compile(
    rf"{_B}(?P<pre>(?:\d{{1,2}}-)?{_FUSED_PREFIX}-?)?(?P<drug>{_alt(SURFACE_TO_CANONICAL)}){_E}",
    re.IGNORECASE,
)
_CLASS_RE = re.compile(rf"{_B}(?P<t>{_alt(DRUG_CLASS_TERMS)}){_E}", re.IGNORECASE)
_AMBIGUOUS_RE = re.compile(rf"{_B}(?P<t>{_alt(AMBIGUOUS_TERMS)}){_E}", re.IGNORECASE)
_ENDPOINT_RE = re.compile(rf"{_B}(?P<t>{_alt(ENDPOINT_TERMS)}){_E}", re.IGNORECASE)
_TARGET_RE = re.compile(rf"{_B}(?P<t>{_alt(TARGET_TERMS)}){_E}", re.IGNORECASE)
_CONTEXT_RE = re.compile(rf"{_B}(?P<t>{_alt(CONTEXT_TERMS)}){_E}", re.IGNORECASE)

_ART = r"(?:(?:a|an|the|one|another|additional|extra|some)\s+)?"
_PHRASE = r"[A-Za-z0-9][A-Za-z0-9\-\(\)]*(?:\s+[A-Za-z0-9][A-Za-z0-9\-\(\)]*){0,2}?"
_GROUP_NOUN = r"(?:(?:functional\s+)?(?:group|groups|moiety|moieties|atom|atoms|substituent|substituents|residue|residues)\s+)"
_ADD_VERB = (
    r"(?:adding|add|adds|added|addition\s+of|introducing|introduce|introduces|introduced|"
    r"introduction\s+of|incorporating|incorporate|incorporates|incorporated|incorporation\s+of|"
    r"attaching|attach|attaches|appending|installing|inserting|insertion\s+of|grafting)"
)
_REPLACE_VERB = r"(?:replacing|replace|replaces|replaced|replacement\s+of|swapping|exchanging)"
_SUBSTITUTE_VERB = r"(?:substituting|substitute|substitutes|substituted|substitution\s+of)"
_REMOVE_VERB = r"(?:removing|remove|removes|removed|removal\s+of|deleting|stripping|eliminating)"
_TARGET_PREP = r"(?:to|into|onto|on|in|at|within)"

_POSITION_PHRASE = (
    r"(?:(?:at|on|in|to)\s+(?:the\s+)?(?:\d{1,2}(?:st|nd|rd|th)?[\s-]?(?:position|carbon)|position\s+\d{1,2}|"
    r"C-?\d{1,2}|ortho|meta|para)(?:[\s-]position)?\s+(?:of|in|on)\s+)"
)
_ADD_RE = re.compile(
    rf"\b(?P<verb>{_ADD_VERB})\s+{_ART}(?P<group>{_PHRASE})\s+(?:{_GROUP_NOUN})?"
    rf"(?:{_POSITION_PHRASE}|(?P<prep>{_TARGET_PREP})\s+){_ART}"
    rf"(?P<target>(?!(?:a|an|the)\s)[A-Za-z][A-Za-z0-9\-]*(?:\s+[A-Za-z][A-Za-z0-9\-]*){{0,2}})",
    re.IGNORECASE,
)
# "replacing the acetyl group of aspirin with fluorine" / "replace X in Y with Z"
_REPLACE_RE = re.compile(
    rf"\b(?P<verb>{_REPLACE_VERB}|{_SUBSTITUTE_VERB})\s+{_ART}(?P<old>{_PHRASE})\s+(?:{_GROUP_NOUN})?"
    rf"(?:(?:of|in|on|from)\s+{_ART}(?P<target>[A-Za-z][A-Za-z0-9\-]*(?:\s+[A-Za-z][A-Za-z0-9\-]*){{0,2}})\s+)?"
    rf"(?:with|by)\s+{_ART}(?P<new>{_PHRASE})(?:\s+{_GROUP_NOUN.strip()})?(?=\s|[.,;?!]|$)",
    re.IGNORECASE,
)
# "substituting a fluorine for the acetyl group in aspirin"
_SUBSTITUTE_FOR_RE = re.compile(
    rf"\b(?P<verb>{_SUBSTITUTE_VERB})\s+{_ART}(?P<new>{_PHRASE})\s+(?:{_GROUP_NOUN})?for\s+{_ART}(?P<old>{_PHRASE})\s+"
    rf"(?:{_GROUP_NOUN})?(?:(?:in|on|of)\s+{_ART}(?P<target>[A-Za-z][A-Za-z0-9\-]*(?:\s+[A-Za-z][A-Za-z0-9\-]*){{0,2}}))?",
    re.IGNORECASE,
)
# "substituting fluorine into aspirin" (substitution, old group unspecified)
_SUBSTITUTE_INTO_RE = re.compile(
    rf"\b(?P<verb>{_SUBSTITUTE_VERB})\s+{_ART}(?P<new>{_PHRASE})\s+(?:{_GROUP_NOUN})?(?P<prep>into|onto|on|in|at)\s+{_ART}"
    rf"(?P<target>[A-Za-z][A-Za-z0-9\-]*(?:\s+[A-Za-z][A-Za-z0-9\-]*){{0,2}})",
    re.IGNORECASE,
)
_REMOVE_RE = re.compile(
    rf"\b(?P<verb>{_REMOVE_VERB})\s+{_ART}(?P<group>{_PHRASE})\s+(?:{_GROUP_NOUN})?(?:(?:from|of|in|on)\s+{_ART}"
    rf"(?P<target>[A-Za-z][A-Za-z0-9\-]*(?:\s+[A-Za-z][A-Za-z0-9\-]*){{0,2}}))?",
    re.IGNORECASE,
)

_MOD_PROCESS_RES = [
    (spec, re.compile(rf"{_B}(?P<t>{spec.process_re}){_E}", re.IGNORECASE)) for spec in MODIFICATIONS
]
_MOD_GROUP_RES = [
    (spec, re.compile(rf"^(?:{spec.group_re})$", re.IGNORECASE)) for spec in MODIFICATIONS
]
_MOD_NEGATION_RE = re.compile(
    r"(?:\bnon-?|\bun(?=fluor|chlor|brom|iod|halogen|methyl|hydroxyl|acetyl|modified|substituted)|"
    r"\bwithout\s+(?:any\s+|a\s+|an\s+|the\s+)?|\blacking\s+(?:a\s+|an\s+|the\s+)?|\bfree\s+of\s+|"
    r"\babsence\s+of\s+(?:a\s+|an\s+|the\s+)?|\bno\s+)$",
    re.IGNORECASE,
)
_NEGATED_MOD_RES = [
    (spec, re.compile(
        rf"(?:\bnon-?|\bun(?=[a-z])|\bwithout\s+(?:any\s+|an?\s+|the\s+)?|\blacking\s+(?:an?\s+|the\s+)?|"
        rf"\bfree\s+of\s+|\babsence\s+of\s+(?:an?\s+|the\s+)?|\bno\s+)(?P<t>{spec.process_re}|{spec.group_re})(?![A-Za-z])",
        re.IGNORECASE))
    for spec in MODIFICATIONS
]

_POSITION_RE = re.compile(
    r"(?:\b(?:at|on|in|to)\s+(?:the\s+)?(?:(?P<n1>\d{1,2})(?:st|nd|rd|th)?[\s-]?(?:position|carbon)|"
    r"(?P<o1>ortho|meta|para)(?:[\s-]position)?|(?:position|carbon)\s+(?P<n2>\d{1,2})|"
    r"(?:C|c)[-\s]?(?P<n3>\d{1,2}))\b)"
    r"|(?:(?<![A-Za-z0-9])(?P<n4>\d{1,2}(?:,\d{1,2})*)-(?=(?:fluoro|chloro|bromo|iodo|methyl|hydroxy|nitro)))"
    r"|(?:(?<![A-Za-z0-9])(?P<o2>ortho|meta|para)-(?=[a-z]))",
    re.IGNORECASE,
)

_COMPARATOR_RE = re.compile(
    rf"{_B}(?P<m>compared\s+(?:with|to)|relative\s+to|versus|vs\.?|better\s+than|superior\s+to|"
    r"more\s+(?:potent|effective|active)\s+than|less\s+toxic\s+than|inferior\s+to|than)\b",
    re.IGNORECASE,
)
_COMBINATION_RE = re.compile(
    rf"{_B}(?P<m>combined\s+with|in\s+combination\s+with|combination\s+(?:of|with)|co-?administ\w+|"
    r"together\s+with|along\s+with|co-treatment\s+with|concurrently\s+with|taken\s+together|"
    r"given\s+together|plus)\b",
    re.IGNORECASE,
)
_COMPARE_VERB_RE = re.compile(r"\b(?:compare|comparing|comparison\s+of|difference[s]?\s+between)\b", re.IGNORECASE)
_STRUCT_PAIR_RES = (
    re.compile(r"\b(?:compare|between)\s+(?P<a>[A-Za-z][A-Za-z0-9\-]{2,35})\s+and\s+(?P<b>[A-Za-z][A-Za-z0-9\-]{2,35})\b", re.IGNORECASE),
    re.compile(r"\b(?P<a>[A-Za-z][A-Za-z0-9\-]{2,35})\s+(?:combined\s+with|versus|vs\.?)\s+(?P<b>[A-Za-z][A-Za-z0-9\-]{2,35})\b", re.IGNORECASE),
)
_STRUCT_SINGLE_RES = (
    re.compile(r"\b(?:of|for|about)\s+(?:the\s+)?(?P<a>[A-Za-z][A-Za-z0-9\-]{2,35})(?:\s*\?|\s|$|[,.])", re.IGNORECASE),
    re.compile(r"^\s*what\s+is\s+(?P<a>[A-Za-z][A-Za-z0-9\-]{2,35})\s*\??\s*$", re.IGNORECASE),
)
_CHEMICAL_SUFFIXES = (
    "ine", "ol", "ide", "ate", "one", "ane", "ene", "yl", "in", "mab", "nib", "vir", "pril", "sartan",
    "statin", "azole", "cillin", "mycin", "cycline", "profen", "oxacin", "gliptin", "tidine", "zepam",
    "barbital", "caine", "fenac", "coxib", "dipine", "olol", "afil", "triptan", "setron", "acid",
)

_DIRECTION_RES = [(re.compile(rf"{_B}(?P<t>{stem}){_E}", re.IGNORECASE), name) for stem, name in DIRECTION_CUES]
_NO_EFFECT_RE = re.compile(
    rf"{_B}(?P<t>no\s+(?:significant\s+)?(?:effect|impact|influence|change|difference)|unchanged)\b", re.IGNORECASE
)
_QUESTION_START_RE = re.compile(r"^\s*(?:does|do|did|can|could|is|are|will|would|whether|how|why|what|which)\b", re.IGNORECASE)
_GENERIC_ENDPOINT_RE = re.compile(
    r"\b(?:improv\w*|enhanc\w*|increas\w*|decreas\w*|reduc\w*|lower\w*|inhibit\w*|suppress\w*|worsen\w*|impair\w*|affects?|prevents?|alters?)\s+"
    r"(?:the\s+|its\s+|their\s+|overall\s+)?(?P<obj>[A-Za-z][A-Za-z0-9\- ]{2,50}?)"
    r"(?=\s+(?:in|when|by|via|through|compared|relative|than|with|at|for|and|but|while|after|upon|during|"
    r"using|following|of\s+(?:a|an|the)\b)\b|[.,;?!]|$)",
    re.IGNORECASE,
)
_EXCIPIENTS = ("mannitol", "lactose", "microcrystalline cellulose", "pvp", "peg", "magnesium stearate", "cyclodextrin", "hpmc")
_EXCIPIENT_ADD_RE = re.compile(
    r"\badding\s+(?:ingredient\s+)?(?P<e>[A-Za-z0-9\-\s]{2,30}?)\s+to\s+(?:a\s+|an\s+)?[A-Za-z0-9\-\s]*formulation\b",
    re.IGNORECASE,
)


# ----------------------------------------------------------------------------
# Validated output models
# ----------------------------------------------------------------------------
_Strict = ConfigDict(extra="forbid", frozen=True)


class ExtractionSpan(BaseModel):
    model_config = _Strict
    field: StrictStr
    value: StrictStr
    text: StrictStr
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class QueryEntity(BaseModel):
    model_config = _Strict
    surface_form: StrictStr
    canonical_name: StrictStr | None
    verified: StrictBool
    relation: Literal["canonical", "synonym", "brand", "unverified"]
    roles: list[StrictStr]
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class ModificationInfo(BaseModel):
    model_config = _Strict
    name: StrictStr                      # canonical process name (fluorination) or the user's group word
    group: StrictStr | None              # functional group being introduced / substituted in
    operation: Literal["addition", "substitution", "removal", "transformation", "unspecified"]
    removed_group: StrictStr | None
    position: StrictStr                  # "unspecified" unless the query states it
    recognized: StrictBool
    target_text: StrictStr | None
    status: Literal["PROPOSED_UNVERIFIED"] = "PROPOSED_UNVERIFIED"
    derivative_identity: Literal["UNRESOLVED"] = "UNRESOLVED"


class HypothesisInfo(BaseModel):
    model_config = _Strict
    direction: Literal["improve", "increase", "decrease", "worsen", "no_effect", "unspecified"]
    negated: StrictBool
    is_question: StrictBool
    cue: StrictStr | None
    all_cues: list[StrictStr]


class UnresolvedEntity(BaseModel):
    model_config = _Strict
    text: StrictStr
    reason: StrictStr
    start: int | None = None
    end: int | None = None


class EvidenceRequirements(BaseModel):
    model_config = _Strict
    identity_compounds: list[StrictStr]
    categories: list[StrictStr]
    needs_direct_modification_evidence: StrictBool
    needs_endpoint_evidence: list[StrictStr]
    needs_comparator_evidence: StrictBool
    needs_combination_evidence: StrictBool
    needs_mechanism_context: StrictBool
    needs_contradictory_search: StrictBool
    needs_excipient_information: StrictBool
    needs_regulatory_label: StrictBool
    needs_toxicity_context: StrictBool


class ResearchQuery(BaseModel):
    """Validated, versioned structured research-query object."""

    model_config = _Strict

    schema_version: Literal["cosin.research-query.v1"] = RESEARCH_QUERY_SCHEMA
    router_version: StrictStr = ROUTER_VERSION
    original_query: StrictStr
    workflow: Literal["A", "B"]
    intent_type: StrictStr
    research_intent: StrictStr
    research_purpose: StrictStr
    confidence: float = Field(ge=0.0, le=1.0)
    entities: list[QueryEntity]
    requested_compounds: list[StrictStr]
    canonical_compounds: dict[str, StrictStr]
    verified_synonyms: dict[str, list[StrictStr]]
    parent_compound: StrictStr | None
    modification: ModificationInfo | None
    hypothesis: HypothesisInfo
    endpoints: list[StrictStr]
    pharmacological_endpoint: StrictStr | None
    biological_targets: list[StrictStr]
    comparator_compounds: list[StrictStr]
    combination_components: list[StrictStr]
    excipients: list[StrictStr]
    experimental_context: list[StrictStr]
    ambiguous_or_unresolved: list[UnresolvedEntity]
    negated_modifications: list[StrictStr] = Field(default_factory=list)
    missing_information: list[StrictStr]
    evidence_requirements: EvidenceRequirements
    spans: list[ExtractionSpan]

    @model_validator(mode="after")
    def _validate_against_query(self) -> "ResearchQuery":
        text = self.original_query
        for span in self.spans:
            if span.end > len(text) or text[span.start:span.end].casefold() != span.text.casefold():
                raise ValueError(f"span for {span.field!r} does not match the original query")
        for entity in self.entities:
            if entity.end > len(text) or text[entity.start:entity.end].casefold() != entity.surface_form.casefold():
                raise ValueError(f"entity {entity.surface_form!r} is not present in the original query")
        surfaces = {entity.surface_form.casefold() for entity in self.entities}
        for name in self.requested_compounds:
            if name.casefold() not in surfaces:
                raise ValueError(f"requested compound {name!r} was not extracted from the query")
        if self.parent_compound is not None and self.parent_compound.casefold() not in {c.casefold() for c in self.requested_compounds}:
            raise ValueError("parent compound must be one of the requested compounds")
        for name in (*self.comparator_compounds, *self.combination_components):
            if name.casefold() not in {c.casefold() for c in self.requested_compounds}:
                raise ValueError(f"{name!r} is not a requested compound")
        if self.modification is not None:
            if not any(span.field == "modification" for span in self.spans):
                raise ValueError("modification has no supporting span")
        if self.endpoints and not any(span.field == "endpoint" for span in self.spans):
            raise ValueError("endpoints have no supporting span")
        return self


@dataclass(frozen=True)
class RouterResult:
    """Agent 0 output. Legacy flat fields are kept; ``research_query`` is authoritative."""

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
    modification_group: str | None = None
    modification_operation: str | None = None
    hypothesis_direction: str = "unspecified"
    comparator_compounds: list[str] = field(default_factory=list)
    combination_components: list[str] = field(default_factory=list)
    router_version: str = ROUTER_VERSION
    research_query: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------
# Extraction internals
# ----------------------------------------------------------------------------
@dataclass
class _Entity:
    surface: str
    start: int
    end: int
    canonical: str | None
    relation: str
    verified: bool
    fused_prefix: str = ""
    roles: list[str] = field(default_factory=list)
    region_start: int = -1  # start of the fused prefix (if any), used for overlap checks

    def __post_init__(self) -> None:
        if self.region_start < 0:
            self.region_start = self.start

    @property
    def key(self) -> str:
        return (self.canonical or self.surface).casefold()


def _looks_chemical(token: str) -> bool:
    low = token.casefold()
    return any(ch.isdigit() for ch in low) or "-" in low or low.endswith(_CHEMICAL_SUFFIXES)


def _candidate_ok(token: str) -> bool:
    low = token.casefold().strip("?.,;: ")
    if len(low) < 3 or low in NON_COMPOUND_WORDS or low in GENERIC_TARGET_WORDS:
        return False
    if low in {t.casefold() for t in ENDPOINT_TERMS} or low in {t.casefold() for t in DRUG_CLASS_TERMS}:
        return False
    if low in AMBIGUOUS_TERMS:
        return False
    if any(spec.name == low or re.fullmatch(spec.process_re, low) or re.fullmatch(spec.group_re, low) for spec in MODIFICATIONS):
        return False
    return True


def _lexicon_entities(text: str) -> list[_Entity]:
    found: list[_Entity] = []
    for match in _DRUG_RE.finditer(text):
        surface = match.group("drug")
        canonical, relation = SURFACE_TO_CANONICAL[surface.casefold()]
        found.append(_Entity(surface.lower(), match.start("drug"), match.end("drug"), canonical, relation, True,
                             fused_prefix=(match.group("pre") or "").lower(),
                             region_start=match.start("pre") if match.group("pre") else match.start("drug")))
    return found


def _extract_entities(text: str) -> tuple[list[_Entity], list[UnresolvedEntity], list[_Entity]]:
    """Return (unique entities, unresolved terms, every mention in query order)."""
    mentions = _lexicon_entities(text)
    entities = list(mentions)
    unresolved: list[UnresolvedEntity] = []

    # Structural cues may reveal explicit compounds outside the closed lexicon.
    # They are accepted only when they look chemical; otherwise they are reported
    # as unresolved instead of being guessed.
    regions = [(e.region_start, e.end) for e in entities]
    candidates: list[tuple[str, int, int]] = []
    for pattern in _STRUCT_PAIR_RES:
        for match in pattern.finditer(text):
            for group in ("a", "b"):
                candidates.append((match.group(group), match.start(group), match.end(group)))
    if not entities:
        for pattern in _STRUCT_SINGLE_RES:
            for match in pattern.finditer(text):
                candidates.append((match.group("a"), match.start("a"), match.end("a")))
    seen_candidate: set[str] = set()
    for token, start, end in candidates:
        low = token.casefold().strip("?.,;: ")
        if any(r_start < end and start < r_end for r_start, r_end in regions):
            continue  # part of an already-recognised (possibly fused) compound name
        if low in seen_candidate or not _candidate_ok(low):
            continue
        seen_candidate.add(low)
        if _looks_chemical(low):
            entities.append(_Entity(low, start, end, None, "unverified", False))
            mentions.append(entities[-1])
        else:
            unresolved.append(UnresolvedEntity(
                text=text[start:end], start=start, end=end,
                reason="term appears in a compound position but is not a recognised or chemically-shaped name; not extracted",
            ))

    for match in _CLASS_RE.finditer(text):
        unresolved.append(UnresolvedEntity(
            text=match.group("t"), start=match.start("t"), end=match.end("t"),
            reason="drug class, not a specific compound; no compound was extracted",
        ))
    for match in _AMBIGUOUS_RE.finditer(text):
        token = match.group("t")
        unresolved.append(UnresolvedEntity(
            text=token, start=match.start("t"), end=match.end("t"),
            reason="ambiguous abbreviation (" + "; ".join(AMBIGUOUS_TERMS[token.lower()]) + "); not resolved",
        ))

    entities.sort(key=lambda e: e.start)
    mentions.sort(key=lambda e: e.start)
    unique: list[_Entity] = []
    by_key: dict[str, _Entity] = {}
    for entity in entities:
        if entity.key in by_key:
            continue
        by_key[entity.key] = entity
        unique.append(entity)
    return unique, unresolved, mentions


def extract_all_compounds(query: str) -> list[str]:
    """Explicitly mentioned compounds (user wording, lower-case), in query order."""
    text = (query or "").strip()
    if not text:
        return []
    entities, _, _ = _extract_entities(text)
    return [entity.surface for entity in entities]


def extract_compound_name(query: str) -> str:
    compounds = extract_all_compounds(query)
    return compounds[0] if compounds else ""


def _sentence_bounds(text: str, index: int) -> tuple[int, int]:
    start = max(text.rfind(". ", 0, index), text.rfind("? ", 0, index), text.rfind("! ", 0, index))
    ends = [pos for pos in (text.find(". ", index), text.find("? ", index), text.find("! ", index)) if pos != -1]
    return (start + 2 if start != -1 else 0), (min(ends) + 1 if ends else len(text))


def _normalize_group(phrase: str) -> tuple[str, ModificationSpec | None]:
    cleaned = " ".join(phrase.casefold().split())
    cleaned = re.sub(r"\s+(?:group|groups|moiety|atom|atoms|substituent|substituents)$", "", cleaned)
    for spec, pattern in _MOD_GROUP_RES:
        if pattern.match(cleaned):
            return spec.group, spec
    return cleaned, None


def _target_entity(target_text: str | None, base: int, entities: list[_Entity]) -> tuple[_Entity | None, bool]:
    """Resolve a syntactic target to an extracted entity. Returns (entity, generic_target)."""
    if not target_text:
        return None, False
    limit = base + len(target_text)
    for entity in entities:
        if base <= entity.start < limit:
            return entity, False
    first = re.match(r"[A-Za-z][A-Za-z0-9\-]*", target_text)
    if first and first.group(0).casefold() in GENERIC_TARGET_WORDS:
        return None, True
    return None, False


def _extract_modification(text: str, entities: list[_Entity]) -> tuple[dict[str, Any] | None, list[ExtractionSpan], list[UnresolvedEntity], list[str]]:
    """Return a modification description (or None), its spans, ambiguity notes and negated modifications."""
    spans: list[ExtractionSpan] = []
    notes: list[UnresolvedEntity] = []
    negated: list[str] = []
    found: dict[str, Any] | None = None

    negated_ranges: list[tuple[int, int]] = []
    for spec, pattern in _NEGATED_MOD_RES:
        for match in pattern.finditer(text):
            negated_ranges.append((match.start(), match.end()))
            negated.append(spec.name)
            notes.append(UnresolvedEntity(
                text=text[match.start():match.end()], start=match.start(), end=match.end(),
                reason="negated modification; not treated as a proposed modification",
            ))

    def negated_at(start: int) -> bool:
        return any(lo <= start < hi for lo, hi in negated_ranges) or bool(_MOD_NEGATION_RE.search(text[max(0, start - 22):start]))

    def build(operation: str, group_text: str | None, span: tuple[int, int], *, removed: str | None = None,
              target: _Entity | None = None, target_text: str | None = None, spec: ModificationSpec | None = None) -> dict[str, Any]:
        group, group_spec = _normalize_group(group_text) if group_text else (None, None)
        spec = spec or group_spec
        name = spec.name if spec else (group or "unspecified modification")
        if operation == "removal" and not (spec and spec.default_operation == "removal"):
            name = f"{group or 'group'} removal"
        if spec and spec.default_operation == "removal" and operation == "addition":
            operation = "removal"
        return {
            "name": name, "group": spec.group if spec else group, "operation": operation,
            "removed_group": _normalize_group(removed)[0] if removed else None,
            "recognized": spec is not None, "span": span, "target": target, "target_text": target_text,
        }

    # 1. Replacement / substitution
    for pattern, kind in ((_REPLACE_RE, "replace"), (_SUBSTITUTE_FOR_RE, "for"), (_SUBSTITUTE_INTO_RE, "into")):
        match = pattern.search(text)
        if not match or negated_at(match.start()):
            continue
        if kind == "for":
            new_text, old_text = match.group("new"), match.group("old")
        elif kind == "into":
            new_text, old_text = match.group("new"), None
        else:
            # "substituting A with B" replaces A by B, exactly like "replacing A with B".
            old_text, new_text = match.group("old"), match.group("new")
        target_text = match.groupdict().get("target")
        target, generic = _target_entity(target_text, match.start("target") if target_text else 0, entities)
        # "replacing aspirin's acetyl group with fluorine" style: allow the old phrase to be a drug itself.
        found = build("substitution", new_text, (match.start(), match.end()), removed=old_text,
                      target=target, target_text=target_text if generic or target is None else target_text)
        break

    # 2. Removal
    if found is None:
        match = _REMOVE_RE.search(text)
        if match and not negated_at(match.start()):
            target_text = match.groupdict().get("target")
            target, _generic = _target_entity(target_text, match.start("target") if target_text else 0, entities)
            found = build("removal", match.group("group"), (match.start(), match.end()), removed=match.group("group"),
                          target=target, target_text=target_text)

    # 3. Addition
    if found is None:
        for match in _ADD_RE.finditer(text):
            if negated_at(match.start()):
                continue
            group_text = match.group("group")
            group, spec = _normalize_group(group_text)
            # An excipient-to-formulation phrase is not a chemical modification.
            if re.search(r"\bformulation\b", match.group("target"), re.IGNORECASE):
                continue
            target_text = match.group("target")
            target, generic = _target_entity(target_text, match.start("target"), entities)
            first_token = re.match(r"[A-Za-z][A-Za-z0-9\-]*", target_text)
            if target is None and not generic and first_token and not _candidate_ok(first_token.group(0)):
                # "adding fluorine to improve ..." — the "target" is not a molecule.
                if first_token.group(0).casefold() not in GENERIC_TARGET_WORDS:
                    continue
            found = build("addition", group_text, (match.start(), match.end()), target=target, target_text=target_text)
            break

    # 4. Named processes / derivative expressions (fluorinated aspirin, aspirin fluorination, 4-fluoroaspirin)
    if found is None:
        for spec, pattern in _MOD_PROCESS_RES:
            for match in pattern.finditer(text):
                if negated_at(match.start("t")):
                    continue
                target = None
                for entity in entities:
                    if entity.start >= match.end("t") and re.match(r"\s+(?:of\s+|in\s+|on\s+)?(?:the\s+)?$", text[match.end("t"):entity.start], re.IGNORECASE):
                        target = entity
                        break
                    if entity.end <= match.start("t") and re.match(r"^\s*$", text[entity.end:match.start("t")]):
                        target = entity
                        break
                found = build(spec.default_operation, spec.group, (match.start("t"), match.end("t")), target=target, spec=spec)
                break
            if found:
                break
    if found is None:
        for entity in entities:
            if entity.fused_prefix:
                prefix = entity.fused_prefix.strip("-")
                position = re.match(r"(\d{1,2})-", prefix)
                bare = re.sub(r"^\d{1,2}-", "", prefix)
                spec = next((s for s in MODIFICATIONS if re.fullmatch(s.group_re, bare, re.IGNORECASE)
                             or re.fullmatch(s.group_re, bare + "ne", re.IGNORECASE)), None)
                start = entity.start - len(entity.fused_prefix)
                found = build("addition", bare, (start, entity.end), target=entity, spec=spec)
                if position:
                    found["fused_position"] = position.group(1)
                break
    # Group-substituted derivative: "fluorine-substituted aspirin", "aspirin bearing a fluorine substituent"
    if found is None:
        for spec in MODIFICATIONS:
            for pattern in (
                re.compile(rf"{_B}(?P<g>{spec.group_re})[\s-]*(?:substituted|containing|bearing|modified)\s+(?:derivative\s+of\s+)?(?:the\s+)?", re.IGNORECASE),
                re.compile(rf"(?P<g>{spec.group_re})\s+(?:{_GROUP_NOUN})?(?:substituent|group|moiety|atom)\s+(?:added\s+)?(?:to|on|in)\s+", re.IGNORECASE),
            ):
                match = pattern.search(text)
                if match and not negated_at(match.start("g")):
                    target = next((e for e in entities if e.start >= match.end()), None)
                    if target is not None and target.start - match.end() > 3:
                        target = None
                    found = build(spec.default_operation, spec.group, (match.start("g"), match.end()), target=target, spec=spec)
                    break
            if found:
                break
    if found is None:
        for entity in entities:
            tail = text[entity.end:entity.end + 60]
            match = re.match(rf"\s*(?:,\s*)?(?:with|bearing|containing|having)\s+{_ART}(?P<g>{_PHRASE})\s+(?:{_GROUP_NOUN})(?:substituent|group|moiety)?", tail, re.IGNORECASE)
            if match:
                group, spec = _normalize_group(match.group("g"))
                if spec is not None and not negated_at(entity.end + match.start("g")):
                    found = build(spec.default_operation, match.group("g"), (entity.end + match.start("g"), entity.end + match.end("g")),
                                  target=entity, spec=spec)
                    break
    if found is not None:
        s, e = found["span"]
        spans.append(ExtractionSpan(field="modification", value=found["name"], text=text[s:e], start=s, end=e))
    return found, spans, notes, negated


def _extract_position(text: str, modification_span: tuple[int, int], fused: str | None) -> tuple[str, ExtractionSpan | None]:
    low, high = max(0, modification_span[0] - 90), min(len(text), modification_span[1] + 90)
    window_matches = [m for m in _POSITION_RE.finditer(text) if low <= m.start() <= high]
    for match in window_matches:
        value = match.group("n1") or match.group("n2") or match.group("n3") or match.group("n4") or match.group("o1") or match.group("o2")
        if value:
            return value.lower(), ExtractionSpan(field="modification_position", value=value.lower(),
                                                 text=text[match.start():match.end()], start=match.start(), end=match.end())
    if fused:
        for match in _DRUG_RE.finditer(text):
            if match.group("pre") and match.group("pre").startswith(fused):
                return fused, ExtractionSpan(field="modification_position", value=fused, text=match.group("pre").rstrip("-"),
                                             start=match.start("pre"), end=match.start("pre") + len(match.group("pre").rstrip("-")))
    return "unspecified", None


def _direction(text: str, endpoints_present: bool) -> tuple[HypothesisInfo, list[ExtractionSpan]]:
    cues: list[tuple[int, int, str, str]] = []
    for pattern, name in _DIRECTION_RES:
        for match in pattern.finditer(text):
            cues.append((match.start("t"), match.end("t"), name, match.group("t")))
    for match in _NO_EFFECT_RE.finditer(text):
        cues.append((match.start("t"), match.end("t"), "no_effect_literal", match.group("t")))
    # drop overlapping duplicates (e.g. "improvement" matched by two stems) keeping earliest/longest
    cues.sort(key=lambda c: (c[0], -(c[1] - c[0])))
    filtered: list[tuple[int, int, str, str]] = []
    for cue in cues:
        if filtered and cue[0] < filtered[-1][1]:
            continue
        filtered.append(cue)
    # prefer decisive cues over weak "affect/change"
    decisive = [c for c in filtered if c[2] not in {"no_effect_candidate"}]
    chosen_list = decisive or filtered
    question = bool(_QUESTION_START_RE.match(text)) or text.rstrip().endswith("?")
    if not chosen_list:
        return HypothesisInfo(direction="unspecified", negated=False, is_question=question, cue=None, all_cues=[]), []
    start, end, name, surface = chosen_list[0]
    negated = name == "no_effect_literal" or bool(NEGATION_WINDOW.search(text[max(0, start - 32):start]))
    if name == "no_effect_literal":
        direction = "no_effect"
    elif name == "no_effect_candidate":
        direction = "no_effect" if negated else "unspecified"
    elif negated:
        direction = "no_effect"
    else:
        direction = name
    span = ExtractionSpan(field="hypothesis_direction", value=direction, text=text[start:end], start=start, end=end)
    return (
        HypothesisInfo(direction=direction, negated=negated, is_question=question, cue=text[start:end],
                       all_cues=[text[c[0]:c[1]] for c in chosen_list]),
        [span],
    )


def _has_hypothesis_direction(lowered: str) -> bool:
    for pattern, name in _DIRECTION_RES:
        if name == "no_effect_candidate":
            continue
        match = pattern.search(lowered)
        if match and not re.match(r"higher|greater|stronger", match.group("t"), re.IGNORECASE):
            return True
    return False


def _extract_endpoints(text: str, entities: list[_Entity]) -> tuple[list[str], list[ExtractionSpan]]:
    matches = [(m.start("t"), m.end("t"), m.group("t")) for m in _ENDPOINT_RE.finditer(text)]
    kept = [m for m in matches if not any(o is not m and o[0] <= m[0] and m[1] <= o[1] and (o[1] - o[0]) > (m[1] - m[0]) for o in matches)]
    endpoints: list[str] = []
    spans: list[ExtractionSpan] = []
    for start, end, surface in sorted(kept):
        value = surface.casefold()
        if value in endpoints:
            continue
        endpoints.append(value)
        spans.append(ExtractionSpan(field="endpoint", value=value, text=text[start:end], start=start, end=end))
    if not endpoints:
        match = _GENERIC_ENDPOINT_RE.search(text)
        if match:
            obj = match.group("obj")
            start = match.start("obj")
            # Cut at a trailing "of/for/in <compound>" so a drug is not part of the endpoint.
            for entity in entities:
                if start <= entity.start < start + len(obj):
                    cut = re.search(r"\s+(?:of|for|in|on)\s+(?:the\s+)?$", text[start:entity.start], re.IGNORECASE)
                    obj = text[start:cut.start() + start] if cut else text[start:entity.start]
                    break
            obj = obj.strip()
            if len(obj) >= 3 and obj.casefold() not in NON_COMPOUND_WORDS and not any(
                    obj.casefold() == e.surface for e in entities):
                real_start = text.casefold().find(obj.casefold(), start)
                endpoints.append(obj.casefold())
                spans.append(ExtractionSpan(field="endpoint", value=obj.casefold(), text=text[real_start:real_start + len(obj)],
                                            start=real_start, end=real_start + len(obj)))
    return endpoints, spans


def _simple_matches(pattern: re.Pattern[str], text: str, field_name: str) -> tuple[list[str], list[ExtractionSpan]]:
    values: list[str] = []
    spans: list[ExtractionSpan] = []
    for match in pattern.finditer(text):
        value = match.group("t").casefold()
        if value in values:
            continue
        values.append(value)
        spans.append(ExtractionSpan(field=field_name, value=value, text=match.group("t"), start=match.start("t"), end=match.end("t")))
    return values, spans


def _extract_excipients(text: str) -> list[str]:
    found: list[str] = []
    match = _EXCIPIENT_ADD_RE.search(text)
    if match:
        candidate = match.group("e").strip().lower()
        if candidate:
            found.append(candidate)
    lowered = text.lower()
    for excipient in _EXCIPIENTS:
        if re.search(rf"{_B}{re.escape(excipient)}{_E}", lowered) and excipient not in found:
            found.append(excipient)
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


def _unique_for(mention: _Entity, entities: list[_Entity]) -> _Entity:
    return next(entity for entity in entities if entity.key == mention.key)


def _comparators(text: str, mentions: list[_Entity], entities: list[_Entity]) -> list[_Entity]:
    chosen: list[_Entity] = []
    for match in _COMPARATOR_RE.finditer(text):
        for mention in mentions:
            gap = mention.region_start - match.end()
            if 0 <= gap <= 40 and not re.search(r"[.?!;]", text[match.end():mention.region_start]):
                entity = _unique_for(mention, entities)
                if entity not in chosen:
                    chosen.append(entity)
                break
    return chosen


def _combination_components(text: str, mentions: list[_Entity], entities: list[_Entity]) -> list[_Entity]:
    chosen: list[_Entity] = []
    for match in _COMBINATION_RE.finditer(text):
        s, e = _sentence_bounds(text, match.start())
        for mention in mentions:
            if s <= mention.start < e:
                entity = _unique_for(mention, entities)
                if entity not in chosen:
                    chosen.append(entity)
    return chosen


def _lookup_focus(text: str, compound: str) -> tuple[str, ExtractionSpan | None]:
    """Recognize a bounded descriptive request and retain the user's exact object.

    Never turn a proposed effect, clinical question or comparator into a lookup
    simply because it mentions a target or a class.
    """
    if not compound:
        return "", None
    subject = re.escape(compound)
    term = r"[a-z0-9α-ω][\wα-ω-]*"
    target = rf"(?P<focus>(?:{term}\s+){{1,4}}(?:receptors?|transporters?|enzymes?|channels?|kinases?|proteins?|pathways?)|{_alt(TARGET_TERMS)})"
    target_request = (
        rf"(?:how\s+(?:does|do)\s+{subject}\s+(?:interact\s+with|bind\s+to|act\s+on|affect|modulate|work\s+on)"
        rf"|what\s+does\s+{subject}\s+do\s+to"
        rf"|(?:describe|explain)\s+(?:how\s+{subject}\s+(?:interacts\s+with|binds\s+to|acts\s+on|affects)"
        rf"|(?:the\s+)?interaction\s+between\s+{subject}\s+and))\s+(?:the\s+)?{target}"
    )
    match = re.fullmatch(target_request + r"[?.!]*", text, re.I)
    if match and not re.search(r"\b(?:and|or|with|versus|vs|more|less|increase|reduce|prevent|improve|compared)\b", match["focus"], re.I):
        field, intent = "biological_target", INTENT_TARGET_LOOKUP
    else:
        # Class names are requested concepts, never inferred compound identities.
        family = rf"(?:{term}\s+){{0,3}}?{term}"
        member = (rf"(?:is\s+{subject}\s+(?:a\s+member\s+of|part\s+of|classified\s+as|considered)"
                  rf"|does\s+{subject}\s+(?:belong\s+to|fall\s+under))\s+(?:(?:a|an|the)\s+)?"
                  rf"(?P<focus>{family})(?:\s+(?:family|class|group)(?:\s+of\s+{term})?)?")
        match = re.fullmatch(member + r"[?.!]*", text, re.I)
        if not match:
            classes = _alt((*DRUG_CLASS_TERMS, "analgesic", "antipyretic", "antidepressant",
                            "antihistamine", "penicillin", "antiviral", "blood thinner"))
            match = re.fullmatch(rf"is\s+{subject}\s+(?:an?\s+)?(?P<focus>(?:{term}\s+){{0,2}}(?:{classes}))[?.!]*", text, re.I)
        if not match:
            general = (rf"(?:what\s+(?:(?:drug|pharmacological)\s+class|class\s+of\s+drug)\s+is\s+{subject}"
                       rf"|(?:which|what)\s+(?:drug\s+)?class\s+does\s+{subject}\s+belong\s+to"
                       rf"|what\s+is\s+the\s+(?:drug\s+)?(?:class|classification)\s+of\s+{subject})")
            return (INTENT_CLASS_LOOKUP, None) if re.fullmatch(general + r"[?.!]*", text, re.I) else ("", None)
        if re.search(r"\b(?:and|or|with|safe|effective|for|to|not|without)\b", match["focus"], re.I):
            return "", None
        field, intent = "drug_class", INTENT_CLASS_LOOKUP
    return intent, ExtractionSpan(field=field, text=match["focus"], value=match["focus"].casefold(),
                                  start=match.start("focus"), end=match.end("focus"))


def _routing_features(lowered: str) -> dict[str, bool]:
    return {
        "combination": any(cue in lowered for cue in COMBINATION_CUES),
        "comparison": any(cue in lowered for cue in COMPARISON_CUES),
        "hypothesis": any(cue in lowered for cue in HYPOTHESIS_CUES) or _has_hypothesis_direction(lowered),
        "formulation": any(cue in lowered for cue in FORMULATION_CUES),
        "mechanism": any(cue in lowered for cue in MECHANISM_CUES),
        "safety": any(cue in lowered for cue in SAFETY_CUES),
        "tox_lookup": any(re.search(p, lowered) for p in TOXICITY_LOOKUP_PATTERNS),
        "lookup": any(re.search(p, lowered) for p in LOOKUP_PATTERNS),
    }


def route_query(query: str, confidence_threshold: float | None = None) -> RouterResult:
    """Deterministically understand a query and route it to Workflow A or B."""
    threshold = (
        confidence_threshold
        if confidence_threshold is not None
        else float(os.getenv("ROUTER_CONFIDENCE_THRESHOLD", "0.5"))
    )
    raw = (query or "").strip()
    lowered = raw.lower()
    entities, unresolved, mentions = _extract_entities(raw)
    focus_intent, focus_span = _lookup_focus(raw, entities[0].surface) if entities else ("", None)
    if not focus_span and entities:
        # Experimental and yes/no questions keep the target even when the
        # whole question does not qualify as a descriptive lookup.
        match = re.search(
            rf"\b{re.escape(entities[0].surface)}\s+(?:interact(?:s)? with|binds? to|acts? on|affects?|modulates?|blocks?|inhibits?)\s+"
            r"(?:the\s+)?(?P<t>[\w-]+(?:\s+[\w-]+){0,3}?\s+(?:receptors?|transporters?|enzymes?|channels?|kinases?|proteins?|pathways?))\b",
            raw, re.I)
        if match and not re.search(r"\b(?:and|or|in|with|compared)\b", match["t"], re.I):
            focus_span = ExtractionSpan(field="biological_target", text=match["t"], value=match["t"].casefold(),
                                        start=match.start("t"), end=match.end("t"))
    # A ligand name inside "dopamine receptors" describes a target. It
    # should not send a second drug into a combination search.
    if focus_span and focus_span.field == "biological_target":
        entities = [e for e in entities if not (focus_span.start <= e.start and e.end <= focus_span.end)]
        mentions = [e for e in mentions if not (focus_span.start <= e.start and e.end <= focus_span.end)]
    spans: list[ExtractionSpan] = []
    missing: list[str] = []

    modification, mod_spans, mod_notes, negated_mods = _extract_modification(raw, entities)
    spans.extend(mod_spans)
    unresolved.extend(mod_notes)

    parent_entity: _Entity | None = None
    parent_surface: str | None = None
    proposed_mod: str | None = None
    mod_group: str | None = None
    mod_operation: str | None = None
    mod_info: ModificationInfo | None = None
    position = None
    if modification is not None:
        target: _Entity | None = modification.get("target")
        target_text = modification.get("target_text")
        generic_target = False
        if target is None and target_text:
            first = re.match(r"[A-Za-z][A-Za-z0-9\-]*", target_text)
            generic_target = bool(first and first.group(0).casefold() in GENERIC_TARGET_WORDS)
            if first and not generic_target and _candidate_ok(first.group(0)) and _looks_chemical(first.group(0)):
                start = raw.casefold().find(first.group(0).casefold())
                target = _Entity(first.group(0).lower(), start, start + len(first.group(0)), None, "unverified", False)
                entities.append(target)
                entities.sort(key=lambda e: e.start)
        if target is None and not generic_target:
            comparison_or_combo = _routing_features(lowered)["comparison"] or _routing_features(lowered)["combination"]
            if len(entities) == 1 and not comparison_or_combo:
                target = entities[0]
            elif len(entities) > 1:
                unresolved.append(UnresolvedEntity(
                    text=raw[modification["span"][0]:modification["span"][1]],
                    reason="modification target is ambiguous: several compounds are mentioned and none is the syntactic target",
                    start=modification["span"][0], end=modification["span"][1],
                ))
        if target is not None and target_text:
            t_start = raw.find(target_text, max(0, modification["span"][0]))
            inside = [e for e in entities if t_start <= e.start < t_start + len(target_text)]
            if len(inside) > 1:
                unresolved.append(UnresolvedEntity(
                    text=target_text, start=t_start, end=t_start + len(target_text),
                    reason="several candidate parent compounds (" + ", ".join(e.surface for e in inside) + "); parent left unresolved",
                ))
                target = None
        if target is not None:
            parent_entity = target
            parent_surface = target.surface
            target.roles.append("parent")
        position_value, position_span = _extract_position(raw, modification["span"], modification.get("fused_position"))
        position = position_value
        if position_span:
            spans.append(position_span)
        proposed_mod = modification["name"]
        mod_group = modification["group"]
        mod_operation = modification["operation"]
        mod_info = ModificationInfo(
            name=proposed_mod, group=mod_group, operation=mod_operation,  # type: ignore[arg-type]
            removed_group=modification["removed_group"], position=position_value,
            recognized=modification["recognized"], target_text=(parent_surface or target_text),
        )
        if not modification["recognized"]:
            unresolved.append(UnresolvedEntity(
                text=raw[modification["span"][0]:modification["span"][1]],
                reason="modification group is not in the closed modification vocabulary; kept verbatim, not interpreted",
                start=modification["span"][0], end=modification["span"][1],
            ))

    for entity in entities:
        if "requested" not in entity.roles:
            entity.roles.insert(0, "requested")

    features = _routing_features(lowered)
    comparators = _comparators(raw, mentions, entities)
    # The parent of a modification is the thing being modified, not its own comparator target.
    for entity in comparators:
        entity.roles.append("comparator")
    combo = _combination_components(raw, mentions, entities) if features["combination"] else []
    for entity in combo:
        entity.roles.append("combination_component")

    hypothesis, direction_spans = _direction(raw, bool(entities))
    spans.extend(direction_spans)
    endpoints, endpoint_spans = _extract_endpoints(raw, entities)
    spans.extend(endpoint_spans)
    targets, target_spans = _simple_matches(_TARGET_RE, raw, "biological_target")
    spans.extend(target_spans)
    contexts, context_spans = _simple_matches(_CONTEXT_RE, raw, "experimental_context")
    spans.extend(context_spans)
    trial = trial_focus(raw) if len(entities) == 1 and not proposed_mod else None
    if trial:
        # Placebo is the control arm, never a chemical identity to look up.
        features["comparison"] = True
        endpoints = [trial.endpoint]
        spans = [span for span in spans if span.field != "endpoint"]
        for kind, value in (("trial_name", trial.name), ("control_arm", "placebo"),
                            ("population", trial.population), ("endpoint", trial.endpoint)):
            if value:
                match = re.search(r"\s+".join(map(re.escape, value.split())), raw, re.I)
                if match:
                    spans.append(ExtractionSpan(field=kind, value=value, text=match.group(),
                                                start=match.start(), end=match.end()))
        contexts = list(dict.fromkeys([*contexts, trial.name, *([trial.population] if trial.population else [])]))
    excipients = _extract_excipients(raw)

    for entity in entities:
        spans.append(ExtractionSpan(field="compound", value=entity.surface, text=raw[entity.start:entity.end],
                                    start=entity.start, end=entity.end))

    compounds = [entity.surface for entity in entities]
    primary = compounds[0] if compounds else ""
    synonyms = {e.surface: verified_synonyms(e.surface) for e in entities if e.verified and verified_synonyms(e.surface)}
    canonical_map = {e.surface: e.canonical for e in entities if e.canonical}
    comparator_names = [e.surface for e in comparators]
    legacy_comparator = "placebo" if trial else (
        parent_surface if (parent_surface and proposed_mod)
        else (compounds[0] if features["comparison"] and len(compounds) >= 2 else None)
    )
    struct_status = (
        "unresolved_underspecified"
        if (proposed_mod and (not parent_surface or not position or position == "unspecified"))
        else "resolved"
    )
    matched_effects = endpoints
    requested_outputs = _extract_requested_outputs(lowered, features["comparison"])
    if len(compounds) != 1:
        focus_intent = ""
    if focus_span and focus_span.field == "biological_target" and focus_span.value not in targets:
        targets.append(focus_span.value)
        spans.append(focus_span)
    if focus_span and focus_span.field == "biological_target" and focus_span.value in endpoints:
        endpoints.remove(focus_span.value)
        spans[:] = [s for s in spans if s.field != "endpoint" or s.value != focus_span.value]

    # Ambiguity note for missing/unspecified fields (never guessed).
    if proposed_mod:
        if not parent_surface:
            missing.append("parent_compound")
        if position == "unspecified":
            missing.append("modification_position")
    if not endpoints and (features["hypothesis"] or proposed_mod):
        missing.append("pharmacological_endpoint")

    def finish(intent: str, workflow: str, confidence: float, ambiguous: bool, reason: str | None, rationale: str) -> RouterResult:
        if not endpoints and "pharmacological_endpoint" in missing and workflow == WORKFLOW_A:
            missing.remove("pharmacological_endpoint")
        if workflow == WORKFLOW_B and not contexts:
            missing.append("experimental_context")
        if workflow == WORKFLOW_B and not targets and not trial and intent in {INTENT_HYPOTHESIS_TEST, INTENT_CHEMICAL_MODIFICATION, INTENT_MECHANISM_QUERY}:
            missing.append("biological_target")
        categories: list[str] = []
        if intent in {INTENT_CLASS_LOOKUP, INTENT_TARGET_LOOKUP}:
            categories = ["identity", "drug_class" if intent == INTENT_CLASS_LOOKUP else "target_interaction"]
        if workflow == WORKFLOW_B:
            categories = ["baseline"]
            if proposed_mod:
                categories += ["direct", "modification"]
            elif len(compounds) >= 2 or features["combination"] or features["comparison"]:
                categories += ["direct", "comparative"]
            else:
                categories += ["direct"]
            if endpoints:
                categories.append("endpoint")
            if not trial or targets:
                categories.append("mechanism")
            categories.append("contradictory")
            if comparator_names and "comparative" not in categories:
                categories.append("comparative")
        requirements = EvidenceRequirements(
            identity_compounds=list(compounds),
            categories=list(dict.fromkeys(categories)),
            needs_direct_modification_evidence=bool(proposed_mod),
            needs_endpoint_evidence=list(endpoints),
            needs_comparator_evidence=bool(trial or comparator_names) or (features["comparison"] and len(compounds) >= 2),
            needs_combination_evidence=bool(combo) or (features["combination"] and len(compounds) >= 2),
            needs_mechanism_context=(workflow == WORKFLOW_B and (not trial or bool(targets))) or intent == INTENT_TARGET_LOOKUP,
            needs_contradictory_search=workflow == WORKFLOW_B,
            needs_excipient_information=intent == INTENT_FORMULATION_CHANGE or bool(excipients),
            needs_regulatory_label=bool(compounds),
            needs_toxicity_context=intent in {INTENT_TOXICITY_LOOKUP, INTENT_SAFETY_QUERY} or "toxicity" in endpoints,
        )
        query_obj = ResearchQuery(
            original_query=raw,
            workflow=workflow,  # type: ignore[arg-type]
            intent_type=intent, research_intent=intent,
            research_purpose=_PURPOSE_BY_INTENT.get(intent, "unspecified"),
            confidence=confidence,
            entities=[QueryEntity(
                surface_form=e.surface, canonical_name=e.canonical, verified=e.verified,
                relation=e.relation,  # type: ignore[arg-type]
                roles=list(dict.fromkeys(e.roles)), start=e.start, end=e.end,
            ) for e in entities],
            requested_compounds=list(compounds),
            canonical_compounds=canonical_map,
            verified_synonyms=synonyms,
            parent_compound=parent_surface,
            modification=mod_info,
            hypothesis=hypothesis,
            endpoints=list(endpoints),
            pharmacological_endpoint=endpoints[0] if endpoints else None,
            biological_targets=list(targets),
            comparator_compounds=comparator_names,
            combination_components=[e.surface for e in combo],
            excipients=list(excipients),
            experimental_context=list(contexts),
            ambiguous_or_unresolved=list(unresolved),
            negated_modifications=list(dict.fromkeys(negated_mods)),
            missing_information=list(dict.fromkeys(missing)),
            evidence_requirements=requirements,
            spans=spans,
        )
        return RouterResult(
            original_query=raw, compound_name=primary, intent_type=intent, workflow=workflow,
            confidence=confidence, is_ambiguous=ambiguous, ambiguity_reason=reason, routing_rationale=rationale,
            compounds=list(compounds), compound_synonyms=synonyms, parent_compound=parent_surface,
            proposed_modification=proposed_mod, modification_position=position, comparator=legacy_comparator,
            structure_resolution_status=struct_status, excipients=list(excipients), proposed_effects=list(matched_effects),
            targets_pathways=list(targets), experimental_context=list(contexts), requested_outputs=requested_outputs,
            comparison_requested=features["comparison"], combination_requested=features["combination"],
            modification_group=mod_group, modification_operation=mod_operation,
            hypothesis_direction=hypothesis.direction, comparator_compounds=comparator_names,
            combination_components=[e.surface for e in combo],
            research_query=query_obj.model_dump(mode="json"),
        )

    has_combination, has_comparison = features["combination"], features["comparison"]
    has_hypothesis, has_formulation = features["hypothesis"], features["formulation"]
    if primary and endpoints and re.search(r"\b(?:affects?|prevents?|alters?)\s+", lowered):
        has_hypothesis = True
    has_mechanism, has_safety = features["mechanism"], features["safety"]
    matches_tox_lookup, matches_lookup = features["tox_lookup"], features["lookup"]
    parent_comp = parent_surface

    if not raw:
        return finish(INTENT_AMBIGUOUS, WORKFLOW_B, 0.0, True, "Empty query provided.",
                      "Empty or unclear input defaults safely to Workflow B.")

    # 1. Drug combination hypothesis -> Workflow B
    if has_combination and (len(compounds) >= 2 or has_hypothesis):
        return finish(
            INTENT_DRUG_COMBINATION, WORKFLOW_B, 0.92 if len(compounds) >= 2 else 0.72, len(compounds) < 2,
            None if len(compounds) >= 2 else "Combination query did not resolve two distinct compounds.",
            "Multi-compound combination query routed to Workflow B investigation.",
        )

    # 2. Formulation modification -> Workflow B
    if has_formulation:
        return finish(
            INTENT_FORMULATION_CHANGE, WORKFLOW_B, 0.90 if primary else 0.70, not bool(primary),
            None if primary else "Formulation query detected without a clear active compound name.",
            "Formulation/excipient signals detected; routed to Workflow B investigation.",
        )

    # 3. Chemical modification hypothesis -> Workflow B
    if proposed_mod:
        return finish(
            INTENT_CHEMICAL_MODIFICATION, WORKFLOW_B, 0.92 if parent_comp else 0.72, not bool(parent_comp),
            None if parent_comp else "Chemical modification detected, but no specific parent compound was named.",
            "Chemical modification hypothesis detected; routed to Workflow B investigation."
            if parent_comp else
            "Chemical modification hypothesis detected without a named parent; routed to Workflow B without resolving a structure.",
        )

    # 4. Compound comparison
    if has_comparison and len(compounds) >= 2:
        pure_chem_compare = (
            "chemical properties" in lowered or "molecular" in lowered
        ) and not has_hypothesis and not matched_effects
        return finish(
            INTENT_COMPOUND_COMPARISON, WORKFLOW_A if pure_chem_compare else WORKFLOW_B, 0.90, False, None,
            "Chemical-property comparison routed to Workflow A (Research Assistant)."
            if pure_chem_compare else "Experimental/activity compound comparison routed to Workflow B investigation.",
        )

    if trial:
        return finish(INTENT_HYPOTHESIS_TEST, WORKFLOW_B, 0.90, False, None,
                      f"Verify the reported {trial.endpoint} comparison against placebo in {trial.name}.")

    descriptive_target = focus_intent == INTENT_TARGET_LOOKUP and bool(
        re.match(r"(?:describe|explain)\s+(?:the\s+)?interaction\s+between\b", lowered))
    if (focus_intent and not has_hypothesis and (not has_safety or descriptive_target) and not has_comparison and not has_combination
            and not contexts and not excipients and entities[0].verified):
        if focus_intent == INTENT_CLASS_LOOKUP:
            if focus_span:
                spans.append(focus_span)
            unresolved[:] = [u for u in unresolved if not u.reason.startswith("drug class,")]
            requested_outputs = ["drug classification"]
            return finish(focus_intent, WORKFLOW_A, 0.90, False, None,
                          "Requested a documented drug class or family membership.")
        requested_outputs = ["documented interaction with the named target"]
        return finish(focus_intent, WORKFLOW_A, 0.90, False, None,
                      "Requested a description of a named biological target interaction.")

    # 5. Factual toxicity/adverse-effect lookup -> Workflow A
    if matches_tox_lookup and primary and not has_hypothesis:
        return finish(INTENT_TOXICITY_LOOKUP, WORKFLOW_A, 0.88, False, None,
                      "Factual toxicity/adverse-effect lookup routed to Workflow A (no model call).")

    # 6. General hypothesis -> Workflow B
    if has_hypothesis and not matches_lookup:
        return finish(
            INTENT_HYPOTHESIS_TEST, WORKFLOW_B, 0.90 if primary else 0.70, not bool(primary),
            None if primary else "Hypothesis detected without a clear compound name.",
            "Scientific hypothesis/comparative claim cues detected; routed to Workflow B.",
        )

    # 7. Safety hypothesis / overdose mechanism -> Workflow B
    if has_safety:
        return finish(
            INTENT_SAFETY_QUERY, WORKFLOW_B, 0.88 if primary else 0.65, not bool(primary),
            None if primary else "Safety query detected without a clear compound name.",
            "Safety/toxicity investigation cues detected; routed to Workflow B.",
        )

    # 8. Mechanism query
    if has_mechanism:
        if re.search(r"^\s*explain\s+(?:the\s+)?metabolism\s+of\s+", lowered) and not has_hypothesis:
            return finish(
                INTENT_GENERAL_EDUCATION, WORKFLOW_A if primary else WORKFLOW_B, 0.80 if primary else 0.45, not bool(primary),
                None if primary else "Compound name could not be identified.",
                "Educational metabolism lookup routed to Workflow A (Research Assistant).",
            )
        return finish(
            INTENT_MECHANISM_QUERY, WORKFLOW_B, 0.85 if primary else 0.60, not bool(primary),
            None if primary else "Mechanism query detected without a clear compound name.",
            "Mechanism/pharmacology investigation routed to Workflow B.",
        )

    # 9. Mixed lookup + hypothesis cues
    if matches_lookup and has_hypothesis:
        return finish(INTENT_AMBIGUOUS, WORKFLOW_B, 0.45, True,
                      "Query contains both factual lookup phrasing and hypothesis/causal cues.",
                      "Ambiguous query routed conservatively to Workflow B.")

    # 10. Clear factual/chemical lookup -> Workflow A
    if matches_lookup and primary:
        intent = INTENT_GENERAL_EDUCATION if ("explain" in lowered or "describe" in lowered) else INTENT_COMPOUND_LOOKUP
        return finish(intent, WORKFLOW_A, 0.92, False, None,
                      "Factual/chemical lookup with identified compound routed to Workflow A (no model call).")

    # 11. Short compound-only query -> Workflow A
    if len(raw.split()) <= 3 and primary and not has_hypothesis:
        return finish(INTENT_COMPOUND_LOOKUP, WORKFLOW_A, 0.85, False, None,
                      "Direct compound query routed to Workflow A (Research Assistant).")

    # 12. Low confidence / unclear -> Ambiguous -> Workflow B
    confidence = 0.40 if primary else 0.25
    if confidence < threshold:
        return finish(
            INTENT_AMBIGUOUS, WORKFLOW_B, confidence, True,
            "Query intent is ambiguous or open-ended." if primary
            else "Could not identify a clear compound name or lookup intent.",
            "Low-confidence/ambiguous query routed conservatively to Workflow B.",
        )
    return finish(INTENT_HYPOTHESIS_TEST, WORKFLOW_B, confidence, False, None, "Routed to Workflow B investigation.")
