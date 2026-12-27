"""Present retrieved records without changing their saved text or identifiers."""
from collections.abc import Mapping
from html import unescape
import re
from urllib.parse import quote, urlsplit

from agents.retrieval.trial_focus import abstract_headings


def _field(record, key):
    value = record.get(key) if isinstance(record, Mapping) else getattr(record, key, "")
    return str(value or "").strip()


def plain_passage(text):
    body = abstract_headings(str(text or ""))
    body = re.sub(r"(?i)<sup[^>]*>", "^", body)
    body = re.sub(r"(?i)<sub[^>]*>", "_", body)
    body = re.sub(r"</?[a-zA-Z][^<>]*>", " ", body)
    return " ".join(unescape(body).split())


def publication_ids(record):
    pmid = _field(record, "pmid")
    pmc = (_field(record, "pmcid") or _field(record, "pmc_id")).upper()
    doi = re.sub(r"^https?://(?:dx\.)?doi.org/", "", _field(record, "doi"), flags=re.I)
    if re.fullmatch(r"[1-9]\d*", pmid):
        yield "PMID " + pmid, f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    if re.fullmatch(r"PMC[1-9]\d*", pmc):
        yield "PMCID " + pmc, f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc}/"
    if re.fullmatch(r"10\.\d{4,9}/[^\s<>]+", doi):
        yield "DOI " + doi, "https://doi.org/" + quote(doi, safe="/:.-_")


def source_link(record, title=None):
    title = (title or _field(record, "source_title") or _field(record, "title")
             or _field(record, "source") or "Source record")
    title = re.sub(r"([\\\[\]])", r"\\\1", plain_passage(title))
    url = _field(record, "source_url")
    try:
        parts = urlsplit(url)
        if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username
                or re.search(r'[\s<>\\]', url)):
            url = ""
    except ValueError:
        url = ""
    identifier, fallback = next(publication_ids(record), ("", ""))
    url = (url or fallback).replace("(", "%28").replace(")", "%29")
    label = f"[{title}]({url})" if url else title
    return f"{label} · {identifier}" if identifier else label


def references(groups):
    """Group the same indexed publication across search paths by external identifier."""
    items = []
    by_id = {}
    for stage, records in groups:
        for record in records:
            keys = [name.casefold() for name, _ in publication_ids(record)]
            if not keys:
                fallback = _field(record, "evidence_id") or _field(record, "record_id")
                if fallback:
                    keys = [fallback]
            item = next((by_id[k] for k in keys if k in by_id), None)
            if item is None:
                item = (record, [])
                items.append(item)
            if stage not in item[1]:
                item[1].append(stage)
            for key in keys:
                by_id[key] = item
    return items
