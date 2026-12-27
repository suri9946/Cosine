"""Shared scope checks for a named trial with a specified outcome and placebo arm."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence


_NAME = re.compile(
    r"\b(?P<trial>[A-Z][A-Z0-9-]{2,24})\s+(?i:(?:randomi[sz]ed\s+)?(?:clinical\s+)?(?:trial|study))\b"
    r"|\b(?i:in|from|during)\s+(?:the\s+)?(?P<lead>[A-Z][A-Z0-9-]{2,24})(?=[,?:]|\s+(?i:did|was|were|found|reported)\b)"
)
_OUTCOME = re.compile(
    r"\b(?:incidence|rate|risk|frequency|occurrence|odds)\s+of\s+(?P<event>[\w-]+(?:\s+[\w-]+){0,5}?)"
    r"(?=\s+(?:among|in|with|than|on|for|between|compared|versus|vs|relative|from|during|after|before|when|by)\b|[,.?!;:]|$)",
    re.I,
)
_BLEEDING = re.compile(r"\bmajor (?:bleeding|ha?emorrhage)\b", re.I)
_OLDER = re.compile(r"\b(?:older (?:adults?|persons?|people|participants?|patients?)|elderly)\b", re.I)
_SECONDARY = re.compile(
    r"\b(?:sub[- ]?stud(?:y|ies)|secondary analys[ie]s|post[- ]hoc|extended follow[- ]up|"
    r"systematic review|meta[- ]analysis|minireview|review|protocol|subgroup|observational|pooled analysis)\b", re.I)
_HEADING = re.compile(
    r"\b(background|objectives?|aims?|purpose|introduction|methods?|results?|findings?|conclusions?|"
    r"discussion|funding|interpretation)\s*:\s*", re.I)
_RELATION = re.compile(r"\b(?:than|versus|vs\.?|compar(?:ed|ison)|relative to|between|differ\w*)\b", re.I)
SENTENCE_BREAK = re.compile(r"(?<=[.!?])(?<!\bvs\.)(?<!\bDr\.)(?<!\be\.g\.)(?<!\bi\.e\.)\s+", re.I)
RANDOM_ALLOCATION = re.compile(r"\b(?:randomi[sz]ed|randomly (?:assigned|allocated))\b", re.I)


def abstract_headings(text: str) -> str:
    """Preserve a section boundary even in adjacent Europe PMC HTML headings."""
    return re.sub(r"(?is)<h[1-6][^>]*>\s*([a-z ]+?)\s*</h[1-6]>\s*", r" \1: ", text).strip()


def _mentions(text: str, terms: Sequence[str]) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(t)}(?!\w)", text, re.I) for t in terms if t)


@dataclass(frozen=True)
class TrialFocus:
    name: str
    endpoint: str
    population: str

    @property
    def outcomes(self) -> tuple[str, ...]:
        if _BLEEDING.fullmatch(self.endpoint):
            return ("major hemorrhage", "major haemorrhage", "major bleeding")
        return (self.endpoint,)

    def search(self, compound: str) -> str:
        events = " OR ".join(f'"{term}"' for term in self.outcomes)
        return f'"{self.name}" AND "{compound}" AND ({events}) AND "placebo"'

    def matches(self, text: str, compounds: Sequence[str]) -> bool:
        return (_mentions(text, (self.name,)) and _mentions(text, compounds)
                and _mentions(text, self.outcomes) and _mentions(text, ("placebo",)))

    def relevant_claim(self, sentence: str, compounds: Sequence[str]) -> bool:
        return bool(_mentions(sentence, compounds) and _mentions(sentence, self.outcomes)
                    and _mentions(sentence, ("placebo",)) and _RELATION.search(sentence))

    def finding(self, title: str, abstract: str, compounds: Sequence[str]) -> str:
        """Return only a quoted comparison from a primary trial candidate.

        Matching an acronym or an endpoint in a methods section is insufficient.
        The finding can point in either direction and still requires verification.
        """
        text = abstract_headings(abstract)
        if not self.matches(f"{title} {text}", compounds):
            return ""
        design = re.split(r"\b(?:results?|findings?|conclusions?)\s*:", text, maxsplit=1, flags=re.I)[0]
        if (_SECONDARY.search(title) or _SECONDARY.search(design)
                or not RANDOM_ALLOCATION.search(design)
                or (self.population and not _OLDER.search(text + " " + title))):
            return ""
        sections = _HEADING.split(text)
        for label, body in zip(sections[1::2], sections[2::2]):
            if not label.casefold().startswith(("result", "finding", "conclusion")):
                continue
            for sentence in SENTENCE_BREAK.split(body.strip()):
                if (not sentence.endswith(".") or sentence.endswith("...") or len(sentence) > 300
                        or sentence.count("(") != sentence.count(")") or sentence.casefold().endswith(" vs.")
                        or sentence not in abstract or re.search(r"\b(?:whether|aimed|hypothes\w*|to evaluate)\b", sentence, re.I)):
                    continue
                if self.relevant_claim(sentence, compounds) and re.search(
                        r"\b(?:higher|lower|more|less|no|similar|differ\w*|increas\w*|decreas\w*|reduc\w*|"
                        r"greater|fewer|unchanged)\b|\d", sentence, re.I):
                    return sentence
        return ""


def trial_focus(question: str) -> TrialFocus | None:
    """Recognize explicit trial, control and outcome spans without guessing a trial ID."""
    name = _NAME.search(question)
    if not name or not re.search(r"\bplacebo\b", question, re.I):
        return None
    outcome = _OUTCOME.search(question)
    event = outcome["event"] if outcome else ""
    if not event:
        bleed = _BLEEDING.search(question)
        if not bleed:
            return None
        event = bleed.group()
    if re.search(r"\b(?:and|or|not|was|were|did)\b", event, re.I):
        return None
    population = _OLDER.search(question)
    return TrialFocus(name["trial"] or name["lead"], " ".join(event.casefold().split()),
                      population.group().casefold() if population else "")
