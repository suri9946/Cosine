"""DailyMed REST API connector for FDA-approved drug product labels (MVP required)."""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import quote

import requests

from agents.retrieval.source_record import SourceRecord, make_source_record
from agents.provider_errors import provider_exception_details

logger = logging.getLogger(__name__)

DAILYMED_BASE = "https://dailymed.nlm.nih.gov/dailymed/services/v2"
DAILYMED_WEB_BASE = "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid="
DEFAULT_TIMEOUT = (15, 35)
USER_AGENT = "COSIN/2.0 (Scientific Drug Research Platform)"

TARGET_SECTION_KEYWORDS = (
    "INDICATIONS AND USAGE",
    "WARNINGS",
    "CLINICAL PHARMACOLOGY",
    "DOSAGE AND ADMINISTRATION",
    "DRUG INTERACTIONS",
)


def _strip_html(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", text or "")
    return " ".join(cleaned.split())


def get_drug_label(drug_name: str, pagesize: int = 3) -> dict[str, Any]:
    """Retrieve DailyMed SPL label sections for a drug name.

    Returns a structured dict with explicit `label_status`:
      - "AVAILABLE": a matching SPL label was retrieved
      - "EMPTY_RESULTS": the search succeeded but found no matching label
      - "TIMEOUT": the provider did not respond before the deadline
      - "ERROR": HTTP/network error or malformed response
    """
    name = (drug_name or "").strip()
    if not name:
        return {
            "label_status": "SKIPPED",
            "drug_name": "",
            "setid": None,
            "title": None,
            "source_url": None,
            "sections": {},
            "message": "No drug name provided for DailyMed lookup.",
        }

    search_url = f"{DAILYMED_BASE}/spls.json?drug_name={quote(name)}&pagesize={pagesize}"
    try:
        resp = requests.get(
            search_url,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=DEFAULT_TIMEOUT,
        )
        if resp.status_code == 404:
            return {
                "label_status": "EMPTY_RESULTS",
                "drug_name": name,
                "setid": None,
                "title": None,
                "source_url": None,
                "sections": {},
                "message": f"DailyMed product label unavailable for '{name}'.",
            }
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict):
            raise ValueError("DailyMed returned a JSON value with an unexpected shape")
    except requests.Timeout as exc:
        logger.warning("DailyMed search timed out for '%s': %s", name, type(exc).__name__)
        return {
            "label_status": "TIMEOUT",
            "drug_name": name,
            "setid": None,
            "title": None,
            "source_url": None,
            "sections": {},
            "message": "DailyMed search timed out.",
            "error_details": provider_exception_details(exc),
        }
    except Exception as exc:
        logger.warning("DailyMed search failed for '%s': %s", name, type(exc).__name__)
        return {
            "label_status": "ERROR",
            "drug_name": name,
            "setid": None,
            "title": None,
            "source_url": None,
            "sections": {},
            "message": f"DailyMed request failed: {type(exc).__name__}",
            "error_details": provider_exception_details(exc),
        }

    items = payload.get("data")
    if not isinstance(items, list):
        return {
            "label_status": "ERROR",
            "drug_name": name,
            "setid": None,
            "title": None,
            "source_url": None,
            "sections": {},
            "message": "DailyMed returned an invalid search-result shape.",
        }
    # Filter out false-positive negated titles (e.g. "NON-ASPIRIN" when searching "aspirin")
    name_low = name.lower()
    filtered_items = [
        it for it in items
        if f"non-{name_low}" not in str(it.get("title") or "").lower()
        and f"non {name_low}" not in str(it.get("title") or "").lower()
    ]
    items = filtered_items
    if not items:
        return {
            "label_status": "EMPTY_RESULTS",
            "drug_name": name,
            "setid": None,
            "title": None,
            "source_url": None,
            "sections": {},
            "message": f"No FDA product label found on DailyMed for '{name}'.",
        }

    first = items[0]
    setid = first.get("setid")
    title = first.get("title") or name
    label_web_url = f"{DAILYMED_WEB_BASE}{setid}" if setid else None

    sections: dict[str, str] = {}
    if setid:
        detail_url = f"{DAILYMED_BASE}/spls/{quote(str(setid))}.json"
        try:
            detail_resp = requests.get(
                detail_url,
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                timeout=DEFAULT_TIMEOUT,
            )
            if detail_resp.ok:
                detail_json = detail_resp.json()
                data_obj = detail_json.get("data") or detail_json
                raw_sections = data_obj.get("sections") if isinstance(data_obj, dict) else None
                if isinstance(raw_sections, list):
                    for sec in raw_sections:
                        if not isinstance(sec, dict):
                            continue
                        sec_title = str(sec.get("title") or sec.get("name") or "").upper()
                        sec_text = _strip_html(str(sec.get("text") or sec.get("content") or ""))
                        if not sec_text:
                            continue
                        for target in TARGET_SECTION_KEYWORDS:
                            if target in sec_title and target not in sections:
                                sections[target] = sec_text[:1000]
        except Exception as exc:
            logger.warning("DailyMed SPL detail fetch failed for setid=%s: %s", setid, type(exc).__name__)

    return {
        "label_status": "AVAILABLE",
        "drug_name": name,
        "setid": setid,
        "title": title,
        "published_date": first.get("published_date"),
        "source_url": label_web_url,
        "sections": sections,
        "message": f"DailyMed SPL retrieved (setid={setid}).",
    }


def dailymed_to_source_records(label_data: dict[str, Any]) -> list[SourceRecord]:
    """Convert DailyMed label dict into normalized SourceRecord entries."""
    if not label_data or label_data.get("label_status") != "AVAILABLE":
        return []

    name = label_data.get("drug_name", "")
    setid = label_data.get("setid")
    title = label_data.get("title") or f"DailyMed Label: {name}"
    url = label_data.get("source_url") or (f"{DAILYMED_WEB_BASE}{setid}" if setid else "https://dailymed.nlm.nih.gov/")
    sections = label_data.get("sections") or {}

    records: list[SourceRecord] = []
    for sec_name, sec_text in sections.items():
        records.append(
            make_source_record(
                provider="dailymed",
                source_url=url,
                title=f"DailyMed ({sec_name}): {title}",
                content=sec_text,
                compound_name=name,
                spl_setid=setid,
                metadata={"section": sec_name, "published_date": label_data.get("published_date")},
            )
        )

    if not records:
        records.append(
            make_source_record(
                provider="dailymed",
                source_url=url,
                title=f"DailyMed SPL Record: {title}",
                content=f"FDA Structured Product Labeling entry for {name} (DailyMed setid: {setid}).",
                compound_name=name,
                spl_setid=setid,
                metadata={"section": "SPL_METADATA", "published_date": label_data.get("published_date")},
            )
        )

    return records
