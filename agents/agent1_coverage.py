"""Agent 1 deterministic evidence validation: relevance classification and coverage.

This module is *Python only*.  The language model may recommend searches and may
flag a record as less relevant than the rules found it, but it can never raise a
record's relevance and it can never declare evidence sufficient.  Sufficiency is
computed here from the requested compounds, the modification, the endpoints, the
direct/indirect evidence found, source quality and supporting/contradicting
findings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from agents.agent0_lexicon import MODIFICATIONS, verified_synonyms
from agents.retrieval.source_record import EvidenceCoverage, SourceRecord, StudyCompoundLink
from agents.retrieval.question_focus import mentions_target
from agents.retrieval.trial_focus import TrialFocus, trial_focus

CONTROLLER_VERSION = "agent1_python_coverage_v5"

CATEGORY_ORDER = (  # strongest first
    "EXACT_DIRECT_EVIDENCE",
    "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE",
    "INDIRECT_MECHANISTIC_EVIDENCE",
    "COMPOUND_MENTION_ONLY",
    "IRRELEVANT_EVIDENCE",
)
_RANK = {name: index for index, name in enumerate(CATEGORY_ORDER)}
RELEVANT_CATEGORIES = frozenset(CATEGORY_ORDER[:3])
LITERATURE_PROVIDERS = frozenset({"pubmed", "europepmc"})
IDENTITY_PROVIDERS = frozenset({"pubchem", "dailymed", "fda_inactive"})

MODEL_VERDICT_TO_CATEGORY = {
    "direct_evidence": "EXACT_DIRECT_EVIDENCE",
    "related_experimental": "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE",
    "indirect_context": "INDIRECT_MECHANISTIC_EVIDENCE",
    "mention_only": "COMPOUND_MENTION_ONLY",
    "unrelated": "IRRELEVANT_EVIDENCE",
}

# endpoint -> (direct measurement terms, mechanistic terms)
_ENDPOINT_SYNONYMS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "anti-inflammatory activity": (("anti-inflammatory", "antiinflammatory", "inflammation", "inflammatory"),
                                   ("prostaglandin", "cyclooxygenase", "cox-1", "cox-2", "nf-kb")),
    "anti-inflammatory": (("anti-inflammatory", "antiinflammatory", "inflammation", "inflammatory"),
                          ("prostaglandin", "cyclooxygenase", "cox-1", "cox-2", "nf-kb")),
    "metabolic stability": (("metabolic stability", "metabolism", "stability", "half-life", "clearance"), ("cyp",)),
    "binding affinity": (("binding affinity", "affinity", "binding", "ic50", "ki"), ()),
    "pharmacokinetic properties": (("pharmacokinetic", "pharmacokinetics", "bioavailability", "half-life"), ()),
    "pharmacokinetics": (("pharmacokinetic", "pharmacokinetics", "bioavailability", "half-life"), ()),
    "platelet aggregation": (("platelet aggregation", "antiplatelet", "platelet"), ("thromboxane", "cyclooxygenase")),
}
# Drug-specific mechanism vocabulary only. Generic words (pathway, receptor, enzyme, mechanism) are deliberately absent:
# they appear in unrelated papers that merely list the drug (e.g. aspirin in colorectal-cancer or preeclampsia studies).
_DEFAULT_MECHANISM_TERMS = ("cyclooxygenase", "cox-1", "cox-2", "cox1", "cox2", "prostaglandin", "thromboxane", "nf-kb", "nf-\u03bab")
_UNRELATED_CONTROL_MARKERS = ("plant extract", "root extract", "methanolic extract", "positive control",
                              "reference drug", "standard drug", "benth.")


@dataclass(frozen=True)
class QueryContext:
    """What the *user* asked for. Built only from the validated Agent 0 object."""

    question: str
    compounds: tuple[str, ...] = ()
    aliases: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # compound -> casefolded names
    parent: str | None = None
    modification: str | None = None
    modification_group: str | None = None
    endpoints: tuple[str, ...] = ()
    targets: tuple[str, ...] = ()
    comparators: tuple[str, ...] = ()
    combination: bool = False
    comparison: bool = False
    needs_excipient: bool = False
    excipients: tuple[str, ...] = ()
    needs_label: bool = False
    needs_contradictory_search: bool = True
    allow_comparator_context: bool = False
    experimental_context: tuple[str, ...] = ()
    trial: TrialFocus | None = None

    @classmethod
    def from_research_query(cls, question: str, rq: Mapping[str, Any] | None) -> "QueryContext":
        rq = rq or {}
        compounds = tuple(str(c) for c in (rq.get("requested_compounds") or []))
        canonical = rq.get("canonical_compounds") or {}
        synonyms = rq.get("verified_synonyms") or {}
        aliases: dict[str, tuple[str, ...]] = {}
        for name in compounds:
            names = {name.casefold()}
            if canonical.get(name):
                names.add(str(canonical[name]).casefold())
            names.update(str(s).casefold() for s in (synonyms.get(name) or []))
            names.update(s.casefold() for s in verified_synonyms(name))
            aliases[name] = tuple(sorted(names, key=lambda n: (-len(n), n)))
        modification = rq.get("modification") or None
        requirements = rq.get("evidence_requirements") or {}
        comparison_intent = str(rq.get("intent_type") or "") == "COMPOUND_COMPARISON"
        trial = trial_focus(question) if len(compounds) == 1 and not modification else None
        return cls(
            question=question,
            trial=trial,
            compounds=compounds,
            aliases=aliases,
            parent=rq.get("parent_compound"),
            modification=(modification or {}).get("name") if modification else None,
            modification_group=(modification or {}).get("group") if modification else None,
            endpoints=tuple(str(e) for e in (rq.get("endpoints") or [])),
            targets=tuple(str(t) for t in (rq.get("biological_targets") or [])),
            experimental_context=tuple(rq.get("experimental_context") or ()),
            comparators=tuple(str(c) for c in (rq.get("comparator_compounds") or [])),
            combination=bool(requirements.get("needs_combination_evidence")),
            comparison=bool(trial or requirements.get("needs_comparator_evidence")) or comparison_intent,
            needs_excipient=bool(requirements.get("needs_excipient_information")),
            excipients=tuple(rq.get("excipients") or ()),
            needs_label=bool(requirements.get("needs_toxicity_context") or re.search(
                r"\b(?:labell?ing|labels?|warnings?|indications?|contraindications?)\b", question, re.I)),
            needs_contradictory_search=bool(requirements.get("needs_contradictory_search", True)),
            allow_comparator_context=bool(modification) or comparison_intent
            or bool(rq.get("comparator_compounds")) or str(rq.get("intent_type") or "") == "HYPOTHESIS_TEST",
        )

    def all_requested_names(self) -> set[str]:
        names: set[str] = set()
        for group in self.aliases.values():
            names.update(group)
        names.update(c.casefold() for c in self.compounds)
        return names


# "aspirin-triggered lipoxin", "aspirin-induced asthma" ... name the drug only as an adjective of something else.
_ADJECTIVAL_SUFFIX = r"(?!-(?:triggered|induced|exacerbated|sensitive|intolerant|like|resistant|treated|free|related|associated|mediated))"


def _present(text: str, name: str) -> bool:
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9]){_ADJECTIVAL_SUFFIX}", text))


def _any_present(text: str, names: Iterable[str]) -> bool:
    return any(_present(text, n) for n in names)


def _mod_near_compound(text: str, ctx: QueryContext, mod_pattern: "re.Pattern[str]", window: int = 140) -> bool:
    """The modification term must occur close to a (non-adjectival) mention of a requested compound."""
    names = [a for c in ctx.compounds for a in ctx.aliases.get(c, (c.casefold(),))]
    for match in mod_pattern.finditer(text):
        around = text[max(0, match.start() - window):match.end() + window]
        if _any_present(around, names):
            return True
    return False


def _modification_pattern(ctx: QueryContext) -> re.Pattern[str] | None:
    if not ctx.modification:
        return None
    name = ctx.modification.casefold()
    for spec in MODIFICATIONS:
        if spec.name == name or (ctx.modification_group and spec.group == ctx.modification_group.casefold()):
            return re.compile(rf"(?<![a-z0-9])(?:{spec.process_re}|{spec.group_re})(?![a-z])", re.IGNORECASE)
    return re.compile(rf"(?<![a-z0-9]){re.escape(name)}\w*", re.IGNORECASE)


def endpoint_terms(endpoint: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    key = endpoint.casefold()
    if key in {"major hemorrhage", "major haemorrhage", "major bleeding"}:
        return (("major hemorrhage", "major haemorrhage", "major bleeding"), ())
    if key in _ENDPOINT_SYNONYMS:
        return _ENDPOINT_SYNONYMS[key]
    return ((key,), ())


def _covers_endpoint(text: str, endpoint: str) -> bool:
    direct, _mech = endpoint_terms(endpoint)
    return any(term in text for term in direct)


def _mentions_mechanism(text: str, ctx: QueryContext) -> bool:
    terms = set(_DEFAULT_MECHANISM_TERMS) | {t.casefold() for t in ctx.targets}
    for endpoint in ctx.endpoints:
        terms.update(endpoint_terms(endpoint)[1])
    return any(term in text for term in terms)


def _grounded(record: SourceRecord, ctx: QueryContext, window: int = 160) -> bool:
    """A requested compound is the actual subject: it is in the title, or sits next to a mechanism/endpoint term.

    Keeps a paper that merely lists the drug in passing (e.g. 'CsA plus aspirin' in a hypotension study)
    from being treated as mechanistic evidence about that drug.
    """
    names = [a for c in ctx.compounds for a in ctx.aliases.get(c, (c.casefold(),))]
    if not names:
        return True
    if _any_present((record.title or "").casefold(), names):
        return True
    text = f"{record.title} {record.content}".casefold()
    terms = set(_DEFAULT_MECHANISM_TERMS) | {t.casefold() for t in ctx.targets}
    for endpoint in ctx.endpoints:
        terms.update(endpoint_terms(endpoint)[0])
        terms.update(endpoint_terms(endpoint)[1])
    for name in names:
        for match in re.finditer(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9]){_ADJECTIVAL_SUFFIX}", text):
            around = text[max(0, match.start() - window):match.end() + window]
            if any(term in around for term in terms):
                return True
    return False


_ABSTRACT_HEADING = re.compile(
    r"(?i)(?<![A-Za-z])(?P<label>BACKGROUND|INTRODUCTION|OBJECTIVE|OBJECTIVES|AIM|AIMS|PURPOSE|METHODS?|"
    r"RESULTS?|FINDINGS?|CONCLUSIONS?|DISCUSSION)\s*:\s*"
)
_FINDING_LABELS = {"RESULT", "RESULTS", "FINDING", "FINDINGS", "CONCLUSION", "CONCLUSIONS"}
_OBJECTIVE_LABELS = {"OBJECTIVE", "OBJECTIVES", "AIM", "AIMS", "PURPOSE"}
_BACKGROUND_LABELS = {"BACKGROUND", "INTRODUCTION", "DISCUSSION"}
_COMPARISON_CUE = re.compile(r"\b(?:compare\w*|versus|vs\.?|both|between|differ\w*|relative to)\b", re.I)


def assess_study_evidence(record: SourceRecord, ctx: QueryContext) -> dict[str, Any]:
    """Classify study-level evidence using labelled findings, not document co-mentions.

    A comparison is direct only when one explicitly reported result sentence
    relates every requested compound to a requested endpoint and contains a
    comparative relation cue. Objectives/background are never findings.
    Unlabelled or ambiguous abstracts remain unassessed for this purpose.
    """
    text = record.content or ""
    if ctx.trial:
        finding = ctx.trial.finding(record.title, text, tuple(ctx.all_requested_names()))
        cited = record.pmid or record.pmc_id or record.doi
        if finding and cited and record.metadata.get("abstract_available") is not False:
            return {"classification": "DIRECT_COMPARATIVE_FINDING", "section": "RESULTS_OR_CONCLUSION",
                    "evidence_sentence": finding}
        return {"classification": "UNASSESSED", "section": None, "evidence_sentence": None}
    # Europe PMC may serialize structured abstracts with HTML headings while
    # PubMed commonly uses ``RESULTS:``. Normalize heading markup without
    # changing or inventing any abstract content.
    text = re.sub(
        r"(?is)<h[1-6][^>]*>\s*(BACKGROUND|INTRODUCTION|OBJECTIVES?|AIMS?|PURPOSE|METHODS?|RESULTS?|FINDINGS?|CONCLUSIONS?|DISCUSSION)\s*</h[1-6]>\s*",
        lambda match: match.group(1) + ": ", text,
    )
    headings = list(_ABSTRACT_HEADING.finditer(text))
    if not headings:
        return {"classification": "UNASSESSED", "section": None, "evidence_sentence": None}
    sections: list[tuple[str, str]] = []
    for index, match in enumerate(headings):
        start = match.end()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        sections.append((match.group("label").upper(), text[start:end].strip()))
    finding_text = " ".join(body for label, body in sections if label in _FINDING_LABELS)
    objective_text = " ".join(body for label, body in sections if label in _OBJECTIVE_LABELS)
    background_text = " ".join(body for label, body in sections if label in _BACKGROUND_LABELS)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", finding_text) if s.strip()]
    requested_names = [ctx.aliases.get(compound, (compound.casefold(),)) for compound in ctx.compounds]
    endpoints = list(ctx.endpoints)
    for sentence in sentences:
        low = sentence.casefold()
        compound_hits = [bool(_any_present(low, aliases)) for aliases in requested_names]
        endpoint_hits = not endpoints or any(_covers_endpoint(low, endpoint) for endpoint in endpoints)
        if ctx.comparison and len(requested_names) > 1:
            if all(compound_hits) and endpoint_hits and _COMPARISON_CUE.search(sentence):
                return {"classification": "DIRECT_COMPARATIVE_FINDING", "section": "RESULTS_OR_CONCLUSION",
                        "evidence_sentence": sentence[:500]}
            if any(compound_hits) and endpoint_hits:
                return {"classification": "INDIVIDUAL_COMPOUND_FINDING", "section": "RESULTS_OR_CONCLUSION",
                        "evidence_sentence": sentence[:500]}
        elif any(compound_hits) and endpoint_hits:
            return {"classification": "INDIVIDUAL_COMPOUND_FINDING", "section": "RESULTS_OR_CONCLUSION",
                    "evidence_sentence": sentence[:500]}
    all_text = f"{record.title} {text}".casefold()
    mentions_compound = _any_present(all_text, ctx.all_requested_names()) if ctx.compounds else False
    if objective_text and mentions_compound:
        return {"classification": "STUDY_OBJECTIVE", "section": "OBJECTIVE", "evidence_sentence": objective_text[:500]}
    if background_text and mentions_compound:
        return {"classification": "BACKGROUND_INFORMATION", "section": "BACKGROUND", "evidence_sentence": background_text[:500]}
    if finding_text and not mentions_compound:
        return {"classification": "UNRELATED_EVIDENCE", "section": "RESULTS_OR_CONCLUSION", "evidence_sentence": None}
    return {"classification": "UNASSESSED", "section": "RESULTS_OR_CONCLUSION" if finding_text else None,
            "evidence_sentence": None}


def mechanism_question(question: str) -> bool:
    return bool(re.search(r"\bmechanisms?\b|\bhow (?:does|do) .{1,80}?\b(?:work|act)\b", question, re.I))


def mechanism_sentences(text: str, names: Iterable[str], targets: Sequence[str] = ()) -> list[str]:
    """Find complete candidate statements. This is topical screening, not entailment."""
    names = {name.casefold() for name in names if name}
    headings = list(_ABSTRACT_HEADING.finditer(text))
    passages = [text] if not headings else [
        text[h.end():headings[i + 1].start() if i + 1 < len(headings) else len(text)]
        for i, h in enumerate(headings) if h.group("label").upper() in _FINDING_LABELS
    ]
    result = []
    for passage in passages:
        for sentence in re.split(r"(?<=[.!?])\s+", passage.strip()):
            low = sentence.casefold()
            if not low.endswith(".") or low.endswith("...") or not _any_present(low, names) or not mentions_target(low, targets):
                continue
            if re.search(r"\b(?:aims?|objective|purpose|designed to|to investigate|to determine|whether)\b", low):
                continue
            action = re.search(
                r"\b(?:inhibit\w*|block\w*|bind\w*|agonis\w*|antagonis\w*|activat\w*|modulat\w*|"
                r"acetylat\w*|suppress\w*|reduc\w*|increas\w*|decreas\w*|interact\w*|mediated)\b", low)
            target = re.search(
                r"\b(?:receptors?|enzymes?|channels?|transporters?|kinases?|pathways?|synthesis|signall?ing|"
                r"reuptake|phosphorylation|expression|proteins?|biosynthesis|[a-z]{2,8}-?\d+[a-z]?)\b", low)
            if action and (target or targets or any(term in low for term in _DEFAULT_MECHANISM_TERMS)):
                result.append(sentence.strip())
    return result


def classify_record(record: SourceRecord, ctx: QueryContext) -> str:
    """Deterministic 5-level relevance category for one record against the user's query."""
    text = f"{record.title} {record.content}".casefold()
    literature = record.provider in LITERATURE_PROVIDERS
    comparator_context = bool(record.metadata.get("comparator_context"))

    if literature and ctx.comparison:
        study = assess_study_evidence(record, ctx)
        if study["classification"] == "DIRECT_COMPARATIVE_FINDING":
            return "EXACT_DIRECT_EVIDENCE"
        if study["classification"] == "INDIVIDUAL_COMPOUND_FINDING":
            return "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE"
        if study["classification"] in {"STUDY_OBJECTIVE", "BACKGROUND_INFORMATION"} and _mentions_mechanism(text, ctx):
            return "INDIRECT_MECHANISTIC_EVIDENCE"
        return "COMPOUND_MENTION_ONLY" if _any_present(text, ctx.all_requested_names()) else "IRRELEVANT_EVIDENCE"

    if record.provider in IDENTITY_PROVIDERS:
        if comparator_context:
            return "INDIRECT_MECHANISTIC_EVIDENCE"
        name = record.compound_name.casefold()
        requested = name in ctx.all_requested_names() or not ctx.compounds
        if record.provider == "fda_inactive":
            return "INDIRECT_MECHANISTIC_EVIDENCE" if ctx.needs_excipient else "COMPOUND_MENTION_ONLY"
        return "INDIRECT_MECHANISTIC_EVIDENCE" if requested else "IRRELEVANT_EVIDENCE"

    group_hits = {c: _any_present(text, ctx.aliases.get(c, (c.casefold(),))) for c in ctx.compounds}
    has_any_comp = any(group_hits.values())
    has_endpoint = (not ctx.endpoints) or any(_covers_endpoint(text, e) for e in ctx.endpoints)
    has_experiment = bool(record.experimental_model)
    unrelated_control = any(marker in text for marker in _UNRELATED_CONTROL_MARKERS)
    mechanism = _mentions_mechanism(text, ctx)
    grounded = literature and _grounded(record, ctx)
    if literature and ctx.targets and not mentions_target(record.content, ctx.targets):
        return "COMPOUND_MENTION_ONLY" if has_any_comp else "IRRELEVANT_EVIDENCE"

    mod_pattern = _modification_pattern(ctx)
    if mod_pattern is not None:
        has_mod = bool(mod_pattern.search(text))
        modified_identity = False
        for compound in ([ctx.parent] if ctx.parent else list(ctx.compounds)):
            for alias in ctx.aliases.get(compound, (compound.casefold(),)):
                a = re.escape(alias)
                group = (ctx.modification_group or "").casefold()
                group_words = r"(?:fluoro|fluorinated|fluorine[- ]substituted|trifluoromethylated)" if "fluor" in group \
                    else rf"(?:{re.escape(group)}\w*)" if group else r"(?:modified)"
                bare_group = re.escape(group) if group else r"modified"
                patterns = (
                    rf"\b{group_words}[- ]+{a}\b",
                    rf"\b{a}[- ]{group_words}\b",
                    rf"\b{a}\b{_ADJECTIVAL_SUFFIX}\s+(?:derivatives?|analogs?|analogues?|congeners?)\b[^.;:!?]{{0,40}}\b(?:{group_words}|{bare_group})",
                    rf"\b{group_words}\s+(?:derivatives?|analogs?|analogues?)\s+of\s+{a}\b{_ADJECTIVAL_SUFFIX}",
                )
                if any(re.search(p, text, re.IGNORECASE) for p in patterns):
                    modified_identity = True
                    break
            if modified_identity:
                break
        if literature and modified_identity and has_endpoint and has_experiment and not unrelated_control:
            return "EXACT_DIRECT_EVIDENCE"
        if literature and has_mod and _mod_near_compound(text, ctx, mod_pattern) and has_endpoint and has_experiment:
            return "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE"
        if has_any_comp and grounded and (mechanism or has_endpoint and not unrelated_control and has_mod):
            return "INDIRECT_MECHANISTIC_EVIDENCE"
        if has_any_comp or has_mod:
            return "COMPOUND_MENTION_ONLY"
        return "IRRELEVANT_EVIDENCE"

    if len(ctx.compounds) >= 2:
        if all(group_hits.values()) and has_endpoint and not unrelated_control:
            return "EXACT_DIRECT_EVIDENCE"
        if all(group_hits.values()):
            return "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE"
        if has_any_comp and mechanism and grounded:
            return "INDIRECT_MECHANISTIC_EVIDENCE"
        return "COMPOUND_MENTION_ONLY" if has_any_comp else "IRRELEVANT_EVIDENCE"

    if literature and (mechanism_question(ctx.question) or ctx.targets):
        if not has_any_comp or unrelated_control:
            return "IRRELEVANT_EVIDENCE"
        if not mechanism_sentences(record.content, ctx.all_requested_names(), ctx.targets):
            return "COMPOUND_MENTION_ONLY"
        if not _ABSTRACT_HEADING.search(record.content):
            return "INDIRECT_MECHANISTIC_EVIDENCE"
    if literature and has_any_comp and has_endpoint and has_experiment and not unrelated_control:
        return "EXACT_DIRECT_EVIDENCE"
    if has_any_comp and (mechanism or has_endpoint) and grounded and not unrelated_control:
        return "INDIRECT_MECHANISTIC_EVIDENCE"
    if has_any_comp:
        return "COMPOUND_MENTION_ONLY"
    if not ctx.compounds and literature and has_endpoint and (mechanism or ctx.endpoints):
        return "INDIRECT_MECHANISTIC_EVIDENCE"
    return "IRRELEVANT_EVIDENCE"


def apply_model_verdict(deterministic: str, verdict: str | None, record: SourceRecord) -> str:
    """The model may only *demote* a literature record; it can never promote anything."""
    if not verdict or record.provider not in LITERATURE_PROVIDERS:
        return deterministic
    proposed = MODEL_VERDICT_TO_CATEGORY.get(verdict)
    if proposed is None:
        return deterministic
    return proposed if _RANK[proposed] > _RANK[deterministic] else deterministic


@dataclass(frozen=True)
class CoverageReport:
    coverage: EvidenceCoverage
    gaps: tuple[str, ...]
    actionable: tuple[str, ...]  # categories a further search could still address
    contradictions: tuple[dict[str, Any], ...]


def _has_abstract(record: SourceRecord) -> bool:
    if record.metadata.get("abstract_available") is False:
        return False
    return len(record.content or "") >= 250


def evaluate_coverage(
    records: Sequence[SourceRecord],
    ctx: QueryContext,
    *,
    identity: Mapping[str, Mapping[str, Any]] | None = None,
    searches_done: Iterable[str] = (),
    graph_fallback_triggered: bool = False,
) -> CoverageReport:
    """Compute category-by-category coverage.  Nothing here consults the language model."""
    identity = identity or {}
    searched = set(searches_done)
    relevant = [r for r in records if r.relevance_category in RELEVANT_CATEGORIES]
    literature = [r for r in relevant if r.provider in LITERATURE_PROVIDERS]
    status: dict[str, str] = {}
    gaps: list[str] = []
    actionable: list[str] = []

    covered_compounds: list[str] = []
    missing_compounds: list[str] = []
    for compound in ctx.compounds:
        bundle = identity.get(compound, {}) or {}
        found = bool((bundle.get("pubchem") or {}).get("found")) or (bundle.get("dailymed") or {}).get("label_status") == "AVAILABLE"
        if found:
            covered_compounds.append(compound)
        elif any(_any_present(f"{r.title} {r.content}".casefold(), ctx.aliases.get(compound, (compound.casefold(),)))
                 for r in literature):
            covered_compounds.append(compound)
        else:
            missing_compounds.append(compound)
            gaps.append(f"Identity of requested compound '{compound}' is not verified by PubChem, DailyMed or relevant literature.")
            actionable.append("baseline")
    status["compound_identity"] = "NOT_APPLICABLE" if not ctx.compounds else (
        "MET" if not missing_compounds else "PARTIAL" if covered_compounds else "NOT_MET")

    exact = [r for r in records if r.relevance_category == "EXACT_DIRECT_EVIDENCE"]
    closely = [r for r in records if r.relevance_category == "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE"]
    if ctx.modification:
        if exact:
            status["modification_relevance"] = "MET"
        elif closely:
            status["modification_relevance"] = "PARTIAL"
            gaps.append(f"No study of the {ctx.modification}-modified {ctx.parent or 'compound'} itself; only related modified compounds.")
            actionable.append("modification")
        else:
            status["modification_relevance"] = "NOT_MET"
            gaps.append(f"No retrieved study evaluates {ctx.modification} of {ctx.parent or 'the requested compound'}.")
            actionable.append("modification")
    else:
        status["modification_relevance"] = "NOT_APPLICABLE"

    study_assessments = [
        {"evidence_id": r.record_id, "provider": r.provider, **assess_study_evidence(r, ctx)}
        for r in records if r.provider in LITERATURE_PROVIDERS
    ]
    comparative = [item for item in study_assessments if item["classification"] == "DIRECT_COMPARATIVE_FINDING"]
    if ctx.trial:
        # A model demotion may restrict use of a candidate but never promote a record.
        exact_ids = {r.record_id for r in exact}
        comparative = [item for item in comparative if item["evidence_id"] in exact_ids]
    endpoints_covered: list[str] = []
    for endpoint in ctx.endpoints:
        if ctx.comparison:
            endpoint_covered = bool(comparative)
        else:
            endpoint_covered = any(_covers_endpoint(f"{r.title} {r.content}".casefold(), endpoint) for r in literature)
        if endpoint_covered:
            endpoints_covered.append(endpoint)
        else:
            gaps.append(f"Requested endpoint '{endpoint}' is not covered by a relevant study.")
            actionable.append("endpoint")
    status["endpoint_relevance"] = "NOT_APPLICABLE" if not ctx.endpoints else (
        "MET" if len(endpoints_covered) == len(ctx.endpoints) else "PARTIAL" if endpoints_covered else "NOT_MET")

    direct_met = bool(comparative) if ctx.comparison else bool(exact)
    status["direct_experimental_evidence"] = "MET" if direct_met else "NOT_MET"
    if not direct_met:
        gaps.append("No EXACT_DIRECT_EVIDENCE record: only related, indirect or mention-only evidence is available.")
        actionable.append("direct")
    status["indirect_supporting_evidence"] = "MET" if (closely or any(
        r.relevance_category == "INDIRECT_MECHANISTIC_EVIDENCE" and r.provider in LITERATURE_PROVIDERS for r in records)) else "NOT_MET"

    mech_hit = (any(mechanism_sentences(r.content, ctx.all_requested_names(), ctx.targets) for r in literature)
                if mechanism_question(ctx.question) or ctx.targets else
                any(_mentions_mechanism(f"{r.title} {r.content}".casefold(), ctx) for r in literature))
    if ctx.trial and not ctx.targets and not mechanism_question(ctx.question):
        status["mechanistic_context"] = "NOT_APPLICABLE"
    else:
        status["mechanistic_context"] = "MET" if mech_hit else "NOT_MET"
    if status["mechanistic_context"] == "NOT_MET":
        gaps.append("No relevant literature supplies mechanistic context.")
        actionable.append("mechanism")

    with_abstract = [r for r in literature if _has_abstract(r)]
    status["source_quality"] = "MET" if with_abstract else ("PARTIAL" if literature else "NOT_MET")
    source_quality = ("ABSTRACT_LEVEL_LITERATURE" if with_abstract else
                      "METADATA_ONLY_LITERATURE" if literature else "NO_RELEVANT_LITERATURE")
    if not with_abstract:
        gaps.append("No relevant literature record has an abstract-level passage; evidence is citation metadata only.")

    if ctx.needs_contradictory_search:
        if "contradictory" in searched:
            status["contradictory_evidence_search"] = "MET"
        else:
            status["contradictory_evidence_search"] = "NOT_MET"
            gaps.append("No contradictory-evidence search completed successfully.")
            actionable.append("contradictory")
    else:
        status["contradictory_evidence_search"] = "NOT_APPLICABLE"

    if ctx.comparison or ctx.comparators:
        status["comparative_evidence"] = "MET" if comparative else "NOT_MET"
        if not comparative:
            gaps.append(f"No eligible {ctx.trial.name} result compared {ctx.trial.endpoint} with placebo."
                        if ctx.trial else "No labelled reported finding relates all compared compounds to the requested endpoint in one comparative statement.")
            actionable.append("comparative")
    else:
        status["comparative_evidence"] = "NOT_APPLICABLE"
    if ctx.combination and len(ctx.compounds) >= 2:
        combo = [r for r in relevant if all(
            _any_present(f"{r.title} {r.content}".casefold(), ctx.aliases.get(c, (c.casefold(),))) for c in ctx.compounds[:2])]
        status["combination_evidence"] = "MET" if combo else "NOT_MET"
        if not combo:
            gaps.append("No relevant study evaluates the named compounds in combination.")
            actionable.append("direct")

    supporting = sum(1 for r in relevant if r.stance == "supporting")
    contradicting_records = [r for r in relevant if r.stance == "contradicting"]
    contradictions = tuple({
        "evidence_id": r.record_id, "title": r.title, "provider": r.provider,
        "source_url": r.source_url, "excerpt": r.content[:240],
    } for r in contradicting_records)

    required = [
        status["compound_identity"], status["direct_experimental_evidence"], status["endpoint_relevance"],
        status["modification_relevance"], status["source_quality"],
    ]
    if ctx.comparison:
        required.append(status["comparative_evidence"])
    if mechanism_question(ctx.question) or ctx.targets:
        required.append(status["mechanistic_context"])
    needs = [s for s in required if s != "NOT_APPLICABLE"]
    contradictory_ok = status["contradictory_evidence_search"] in {"MET", "NOT_APPLICABLE"}
    if all(s == "MET" for s in needs) and contradictory_ok:
        sufficiency = "SUFFICIENT"
    elif relevant:
        sufficiency = "PARTIAL"
    else:
        sufficiency = "INSUFFICIENT"

    coverage = EvidenceCoverage(
        compounds_covered=covered_compounds,
        compounds_missing=missing_compounds,
        direct_evidence_found=direct_met,
        endpoints_covered=endpoints_covered,
        experimental_models_present=any(bool(r.experimental_model) for r in relevant),
        supporting_count=supporting,
        contradicting_count=len(contradicting_records),
        graph_fallback_triggered=graph_fallback_triggered,
        missing_information=list(dict.fromkeys(gaps)),
        sufficiency_status=sufficiency,
        requirement_status=status,
        requirement_evidence=study_assessments,
        source_quality=source_quality,
        controller_version=CONTROLLER_VERSION,
    )
    return CoverageReport(coverage, tuple(dict.fromkeys(gaps)), tuple(dict.fromkeys(actionable)), contradictions)


# ----------------------------------------------------------------------------
# Study-compound links: offline, lexicon-labelled, never network lookups.
# ----------------------------------------------------------------------------
def _role_from_text(local_text: str) -> str:
    low = local_text.lower()
    if re.search(r"\b(tested|administered|treated|co[- ]administered)\b.{0,100}\b(together|combination|combined|concurrently)\b", low):
        return "tested_together"
    if re.search(r"\b(separately|individual arms|monotherapy|single[- ]agent)\b", low):
        return "tested_separately"
    if re.search(r"\b(comparator|control arm|compared with|versus|\bvs\.?\b)\b", low):
        return "comparator"
    return "mentioned"


def build_study_links(
    records: Sequence[SourceRecord],
    run_id: str,
    resolved_identity: Mapping[str, Mapping[str, Any]],
) -> list[StudyCompoundLink]:
    """Label which known compounds each *literature* record mentions.

    The global lexicon only labels mentions in text.  No provider is queried here, so
    a compound that merely appears in a study can never become a searched or
    requested compound.  Only compounds whose identity was resolved through the
    approved tools carry structure data.
    """
    from agents.agent0_lexicon import SURFACE_TO_CANONICAL

    links: list[StudyCompoundLink] = []
    by_name = {name.casefold(): (name, (bundle or {}).get("pubchem") or {}) for name, bundle in resolved_identity.items()}
    for record in records:
        if record.provider not in LITERATURE_PROVIDERS:
            continue
        study_text = f"{record.title} {record.content}"
        seen: set[str] = set()
        for surface, (canonical, _relation) in SURFACE_TO_CANONICAL.items():
            if canonical in seen:
                continue
            matches = list(re.finditer(rf"(?<![A-Za-z0-9]){re.escape(surface)}(?![A-Za-z0-9])", study_text, re.IGNORECASE))
            if not matches:
                continue
            seen.add(canonical)
            excerpts = [study_text[max(0, m.start() - 120):min(len(study_text), m.end() + 120)] for m in matches[:5]]
            bundle = (by_name.get(surface) or by_name.get(canonical) or ("", {}))[1]
            links.append(StudyCompoundLink(
                run_id=run_id, evidence_id=record.record_id, compound_name=surface,
                role=_role_from_text(" ".join(excerpts)),
                resolution_status="resolved" if bundle.get("found") else "unresolved",
                pubchem_cid=bundle.get("cid"), molecular_formula=bundle.get("molecular_formula"),
                molecular_weight=bundle.get("molecular_weight"), inchikey=bundle.get("inchikey"),
                smiles=bundle.get("canonical_smiles"), structure_source_url=bundle.get("pubchem_url"),
                evidence_excerpt=" … ".join(excerpts)[:500],
            ))
    return links
