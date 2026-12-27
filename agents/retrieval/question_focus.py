"""Query construction and passage selection for scoped, extractive lookups."""
from __future__ import annotations

from dataclasses import replace
import re
from typing import Any, Mapping, Sequence

from agents.agent0_router import INTENT_CLASS_LOOKUP, INTENT_TARGET_LOOKUP
from agents.retrieval.source_record import SourceRecord

FOCUSED_LOOKUPS = {INTENT_CLASS_LOOKUP, INTENT_TARGET_LOOKUP}


def focus_terms(query: Mapping[str, Any]) -> tuple[str, list[str]]:
    """Use only spans extracted from the question and verified name variants."""
    kind = "drug_class" if query.get("intent_type") == INTENT_CLASS_LOOKUP else "biological_target"
    spans = [s for s in query.get("spans", []) if s.get("field") == kind]
    focus = max((s["value"] for s in spans), key=len, default="")
    compounds = query.get("requested_compounds") or []
    if not compounds:
        return focus, []
    name = compounds[0]
    aliases = (query.get("verified_synonyms") or {}).get(name, [])
    return focus, list(dict.fromkeys([name, *aliases]))


def _variants(focus: str) -> list[str]:
    if not focus:
        return []
    forms = [focus]
    if focus.endswith("s") and not focus.endswith(("ss", "is", "us")):
        forms.append(focus[:-1])
    elif focus[-1].isalpha() and not focus.endswith("s"):
        forms.append(focus + "s")
    return forms


def search_group(terms: Sequence[str]) -> str:
    terms = list(dict.fromkeys(t.strip().replace('"', '') for t in terms if t.strip()))
    parts = [f'"{t}"' for t in terms if t]
    return "(" + " OR ".join(parts) + ")" if len(parts) > 1 else " ".join(parts)


def target_group(focus: str) -> str:
    return search_group(_variants(focus))


def mentions_target(text: str, targets: Sequence[str]) -> bool:
    return not targets or any(re.search(rf"(?<!\w){re.escape(form)}(?!\w)", text, re.I)
                              for target in targets for form in _variants(target))


def lookup_query(query: Mapping[str, Any]) -> str:
    focus, names = focus_terms(query)
    if not names:
        return ""
    if focus:
        concept = target_group(focus)
    elif query.get("intent_type") == INTENT_CLASS_LOOKUP:
        concept = search_group(["drug class", "pharmacological classification", "classified as"])
    else:
        return ""
    return search_group(names[:2]) + " AND " + concept


def _passages(text: str):
    # Objectives and methods are search context, never answers to a lookup.
    headings = re.split(r"\b(background|introduction|objectives?|aims?|purpose|methods?|results?|findings?|conclusions?)\s*:\s*",
                        text, flags=re.I)
    for index in range(0, len(headings), 2):
        if index and headings[index-1].lower().startswith(("objective", "aim", "purpose", "method")):
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", headings[index].strip()):
            if not sentence.endswith(".") or sentence.endswith("...") or len(sentence) > 480:
                continue
            if re.search(r"<[^>]+>|\b(?:aimed|whether|hypothes\w*|we propose|to investigate|to evaluate|"
                         r"to determine|designed to|we tested|we investigated|we examined)\b", sentence, re.I):
                continue
            yield sentence


def _answer_passage(record: SourceRecord, query: Mapping[str, Any]) -> tuple[str, str]:
    focus, names = focus_terms(query)
    if not names or record.metadata.get("abstract_available") is False:
        return "", ""
    if not (record.pmid or record.pmc_id or record.doi or record.pubchem_cid or record.spl_setid):
        return "", ""
    is_class = query.get("intent_type") == INTENT_CLASS_LOOKUP
    if record.metadata.get("section") == "atc_classification":
        if not is_class or record.provider != "pubchem" or record.compound_name.casefold() != names[0].casefold():
            return "", ""
        if not focus or any(re.fullmatch(r"[A-Z]\d{2}[A-Z]{0,2}(?:\d{2})?\s*[-–:]\s*" + re.escape(term),
                                         part.strip(), re.I)
                            for part in record.content.split("|") for term in _variants(focus)):
            return "classification", record.content
        # A different classification alone does not rule out membership.
        return "context", record.content
    subject = r"(?<![\w-])(?:" + "|".join(map(re.escape, names)) + r")(?![\w-])"
    concept = r"\b(?:" + "|".join(map(re.escape, _variants(focus))) + r")\b"
    if not focus:
        return "", ""
    if is_class:
        link = (r"\s+(?:is|was|belongs to|is classified as|is considered)\s+(?:not\s+)?"
                r"(?:(?:an?|the)\s+)?(?:(?:member of the|type of)\s+)?")
        relation = subject + link + concept + r"(?=[.,;:]|\s+(?:and|that|which|used|with)\b)"
    else:
        # Require an expressed relationship. Two names in a list are insufficient.
        action = (r"(?:antagonis\w*|antagoniz\w*|agonis\w*|inhibit\w*|activat\w*|"
                  r"modulat\w*|blocks?|blockade|blocking|blocked|bind\w*|interacts?|interaction)")
        # Do not cross another agent ("X and Y ...", "X was compared
        # with Y ...") to borrow Y's interaction.
        bridge = (r"(?:\s+(?:is|was|does|not|can|may|an?|the|acts?|as|at|known|to|by|"
                  r"exerts?|its|effects?|primarily|directly|competitively|potently|selectively|"
                  r"non-?selective|competitive|reversible|weak|potent)){0,8}\s+")
        relation = (subject + bridge + "(?:" + action +
                    r"(?:\s+(?:of|the|to|at|with|on|both)){0,4}\s+" + concept + "|" + concept +
                    r"\s+" + action + r")\b")
    matches = [s for s in _passages(record.content) if re.search(relation, s, re.I)]
    if not matches:
        return "", ""
    return ("classification" if is_class else "interaction"), min(matches, key=len)


def rank_lookup(records: Sequence[SourceRecord], query: Mapping[str, Any]) -> list[SourceRecord]:
    """Retain the original text, IDs and a verbatim excerpt for the answer."""
    ranked = []
    for record in records:
        role, passage = _answer_passage(record, query)
        is_answer = role in {"classification", "interaction"}
        if not role and record.metadata.get("section") != "properties":
            continue
        metadata = {**record.metadata, "lookup_role": role or "identity", "lookup_passage": passage}
        ranked.append(replace(record, metadata=metadata, stance="neutral",
                              evidence_directness="unknown", relevance_category="INDIRECT_MECHANISTIC_EVIDENCE"
                              if is_answer else "COMPOUND_MENTION_ONLY",
                              relevance_score=2.0 if is_answer else 1.0 if role else 0.0))
    return sorted(ranked, key=lambda r: (-r.relevance_score, len(r.metadata["lookup_passage"])))


def format_lookup(query: Mapping[str, Any], evidence: Sequence[Mapping[str, Any]]) -> tuple[str, bool]:
    focus, names = focus_terms(query)
    label = focus or "drug classification"
    lines = []
    answered = False
    for record in evidence:
        details = record.get("metadata") or {}
        excerpt = details.get("lookup_passage")
        if not excerpt or excerpt not in str(record.get("text") or "") or not record.get("evidence_id"):
            continue
        citation = next((f"{prefix} {record[key]}" for key, prefix in (
            ("pmid", "PMID"), ("pmc_id", "PMCID"), ("doi", "DOI"), ("pubchem_cid", "PubChem CID"),
            ("spl_setid", "DailyMed SETID")) if record.get(key)), "")
        if not citation:
            continue
        if details.get("lookup_role") in {"interaction", "classification"}:
            answered = True
        elif details.get("lookup_role") != "context":
            continue
        label_text = "Recorded ATC classification" if details.get("section") == "atc_classification" else "Source passage"
        lines.append(f"**{label_text}**  \n“{excerpt}”  \n{citation} · source {record['rank']}")
        if len(lines) == 2:
            break
    if not answered:
        gap = (f"The retrieved sources did not establish whether {names[0]} belongs to the {focus} class. "
               "A different listed classification alone cannot rule this out."
               if query.get("intent_type") == INTENT_CLASS_LOOKUP and focus and names else
               f"No explicit passage about {label} was found for this compound.")
        lines.insert(0, gap)
    return "\n\n".join(lines), answered
