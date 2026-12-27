"""PubChem PUG REST and PUG-View connector with in-memory LRU caching."""

from __future__ import annotations

import base64
import logging
import os
import re
from functools import lru_cache
from typing import Any
from urllib.parse import quote

import requests

from agents.retrieval.source_record import SourceRecord, ToxicityContext, make_source_record
from agents.provider_errors import provider_exception_details

logger = logging.getLogger(__name__)

PUG_REST_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
PUG_VIEW_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view"
DEFAULT_TIMEOUT = (10, 25)
USER_AGENT = "COSIN/2.0 (Scientific Drug Research Platform)"

PROPERTY_FIELDS = (
    "MolecularFormula,MolecularWeight,IUPACName,InChIKey,"
    "CanonicalSMILES,IsomericSMILES,ConnectivitySMILES,"
    "XLogP,TPSA,HBondDonorCount,HBondAcceptorCount"
)


def _get_json(url: str) -> dict[str, Any] | None:
    resp = requests.get(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        timeout=DEFAULT_TIMEOUT,
    )
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict):
        raise ValueError("PubChem returned a JSON value with an unexpected shape")
    return data


def _get_bytes(url: str) -> bytes | None:
    resp = requests.get(
        url,
        headers={"User-Agent": USER_AGENT},
        timeout=DEFAULT_TIMEOUT,
    )
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.content or None


def _extract_pug_view_strings(node: Any, collected: list[str], limit: int = 6) -> None:
    if len(collected) >= limit:
        return
    if isinstance(node, dict):
        if "StringWithMarkup" in node and isinstance(node["StringWithMarkup"], list):
            for item in node["StringWithMarkup"]:
                if isinstance(item, dict) and item.get("String"):
                    text = str(item["String"]).strip()
                    if text and text not in collected:
                        collected.append(text)
                        if len(collected) >= limit:
                            return
        for val in node.values():
            _extract_pug_view_strings(val, collected, limit)
    elif isinstance(node, list):
        for item in node:
            _extract_pug_view_strings(item, collected, limit)


def _classification_entries(node: Any) -> list[str]:
    """Retain labeled ATC hierarchy entries, separate from general notes."""
    entries: list[str] = []
    def visit(value: Any) -> None:
        if isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, dict):
            if re.search(r"\bATC\b|anatomical therapeutic chemical", str(value.get("TOCHeading", "")), re.I):
                _extract_pug_view_strings(value, entries, limit=80)
            else:
                for key in ("Record", "Section"):
                    visit(value.get(key))
    visit(node)
    return [entry for entry in entries if re.match(r"^[A-Z]\d{2}[A-Z]{0,2}(?:\d{2})?\s*[-–:]\s*\S", entry)]


@lru_cache(maxsize=int(os.getenv("PUBCHEM_CACHE_SIZE", "128")))
def _lookup_compound_cached(normalized_name: str) -> dict[str, Any]:
    if not normalized_name:
        return {"found": False, "status": "SKIPPED", "compound_name": "", "error": "Empty compound name"}

    encoded = quote(normalized_name)
    cid_payload = _get_json(f"{PUG_REST_BASE}/compound/name/{encoded}/cids/JSON")
    if cid_payload is None:
        cids = []
    else:
        identifiers = cid_payload.get("IdentifierList")
        if not isinstance(identifiers, dict) or not isinstance(identifiers.get("CID"), list):
            raise ValueError("PubChem returned an invalid compound-identity response")
        cids = identifiers["CID"]
    if not cids:
        return {
            "found": False,
            "status": "NOT_FOUND",
            "compound_name": normalized_name,
            "cid": None,
            "error": f"Compound '{normalized_name}' not found in PubChem",
        }

    cid = int(cids[0])
    props_payload = _get_json(f"{PUG_REST_BASE}/compound/cid/{cid}/property/{PROPERTY_FIELDS}/JSON")
    if not isinstance(props_payload, dict):
        raise ValueError("PubChem returned an invalid compound-properties response")
    property_table = props_payload.get("PropertyTable")
    if not isinstance(property_table, dict) or not isinstance(property_table.get("Properties"), list):
        raise ValueError("PubChem returned an invalid compound-properties response")
    props_list = property_table["Properties"]
    props = props_list[0] if props_list else {}

    smiles = (
        props.get("CanonicalSMILES")
        or props.get("IsomericSMILES")
        or props.get("ConnectivitySMILES")
    )

    mw_raw = props.get("MolecularWeight")
    try:
        mw = float(mw_raw) if mw_raw is not None else None
    except (TypeError, ValueError):
        mw = None

    # Fetch 2D PNG depiction
    try:
        png_bytes = _get_bytes(f"{PUG_REST_BASE}/compound/cid/{cid}/PNG")
    except requests.RequestException as exc:
        logger.warning("PubChem structure depiction request failed: %s", type(exc).__name__)
        png_bytes = None
    png_b64 = base64.b64encode(png_bytes).decode("ascii") if png_bytes else None

    # Fetch top synonyms for Agent 3 query expansion
    try:
        syn_payload = _get_json(f"{PUG_REST_BASE}/compound/cid/{cid}/synonyms/JSON")
    except (requests.RequestException, ValueError) as exc:
        logger.warning("PubChem synonyms request failed: %s", type(exc).__name__)
        syn_payload = None
    syn_info = (syn_payload or {}).get("InformationList", {}).get("Information", [])
    synonyms = list(syn_info[0].get("Synonym", []))[:10] if syn_info else []

    # Fetch PUG-View pharmacology & safety summaries
    try:
        pharm_payload = _get_json(
            f"{PUG_VIEW_BASE}/data/compound/{cid}/JSON?heading=Pharmacology+and+Biochemistry"
        )
    except (requests.RequestException, ValueError) as exc:
        logger.warning("PubChem pharmacology annotation request failed: %s", type(exc).__name__)
        pharm_payload = None
    pharm_notes: list[str] = []
    if pharm_payload:
        _extract_pug_view_strings(pharm_payload, pharm_notes, limit=5)

    try:
        safety_payload = _get_json(
            f"{PUG_VIEW_BASE}/data/compound/{cid}/JSON?heading=Safety+and+Hazards"
        )
    except (requests.RequestException, ValueError) as exc:
        logger.warning("PubChem safety annotation request failed: %s", type(exc).__name__)
        safety_payload = None
    safety_notes: list[str] = []
    if safety_payload:
        _extract_pug_view_strings(safety_payload, safety_notes, limit=4)

    return {
        "found": True,
        "status": "AVAILABLE",
        "compound_name": normalized_name,
        "cid": cid,
        "pubchem_url": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}",
        "molecular_formula": props.get("MolecularFormula"),
        "molecular_weight": mw,
        "iupac_name": props.get("IUPACName"),
        "inchikey": props.get("InChIKey"),
        "canonical_smiles": smiles,
        "isomeric_smiles": props.get("IsomericSMILES"),
        "xlogp": props.get("XLogP"),
        "tpsa": props.get("TPSA"),
        "hbond_donor_count": props.get("HBondDonorCount"),
        "hbond_acceptor_count": props.get("HBondAcceptorCount"),
        "synonyms": synonyms,
        "pharmacology_notes": pharm_notes,
        "atc_classification": _classification_entries(pharm_payload),
        "safety_notes": safety_notes,
        "structure_png_b64": png_b64,
    }


def lookup_compound(compound_name: str) -> dict[str, Any]:
    """Look up compound properties, structure PNG, synonyms, and annotations in PubChem."""
    normalized = (compound_name or "").strip().lower()
    try:
        return dict(_lookup_compound_cached(normalized))
    except requests.Timeout as exc:
        logger.warning("PubChem request timed out: %s", type(exc).__name__)
        return {"found": False, "status": "TIMEOUT", "compound_name": normalized,
                "error": "PubChem request timed out", "error_details": provider_exception_details(exc)}
    except requests.RequestException as exc:
        logger.warning("PubChem request failed: %s", type(exc).__name__)
        return {"found": False, "status": "ERROR", "compound_name": normalized,
                "error": "PubChem request failed", "error_details": provider_exception_details(exc)}
    except (ValueError, TypeError) as exc:
        logger.warning("PubChem response was invalid: %s", type(exc).__name__)
        return {"found": False, "status": "ERROR", "compound_name": normalized,
                "error": "PubChem returned an invalid response", "error_details": provider_exception_details(exc)}


def pubchem_to_source_records(compound_data: dict[str, Any]) -> list[SourceRecord]:
    """Convert PubChem lookup dict into normalized SourceRecord entries."""
    if not compound_data or not compound_data.get("found"):
        return []

    cid = compound_data.get("cid")
    name = compound_data.get("compound_name", "")
    url = compound_data.get("pubchem_url", f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}")
    records: list[SourceRecord] = []

    prop_summary = (
        f"PubChem CID {cid} ({name}): Formula {compound_data.get('molecular_formula')}; "
        f"MW {compound_data.get('molecular_weight')} g/mol; "
        f"IUPAC {compound_data.get('iupac_name')}; "
        f"SMILES {compound_data.get('canonical_smiles')}; "
        f"XLogP {compound_data.get('xlogp')}; TPSA {compound_data.get('tpsa')}."
    )
    records.append(
        make_source_record(
            provider="pubchem",
            source_url=url,
            title=f"PubChem Compound Summary: {name} (CID {cid})",
            content=prop_summary,
            compound_name=name,
            pubchem_cid=cid,
            metadata={"section": "properties"},
        )
    )

    pharm_notes = compound_data.get("pharmacology_notes") or []
    if pharm_notes:
        records.append(
            make_source_record(
                provider="pubchem",
                source_url=f"{url}#section=Pharmacology-and-Biochemistry",
                title=f"PubChem Pharmacology & Biochemistry: {name}",
                content=" ".join(pharm_notes),
                compound_name=name,
                pubchem_cid=cid,
                metadata={"section": "pharmacology"},
            )
        )

    safety_notes = compound_data.get("safety_notes") or []
    if safety_notes:
        records.append(
            make_source_record(
                provider="pubchem",
                source_url=f"{url}#section=Safety-and-Hazards",
                title=f"PubChem Safety & Hazards: {name}",
                content=" ".join(safety_notes),
                compound_name=name,
                pubchem_cid=cid,
                metadata={"section": "safety"},
            )
        )

    return records


def _parse_tox_fields(text: str) -> dict[str, str]:
    low = (text or "").lower()
    dose_m = re.search(r"(\d+(?:\.\d+)?\s*(?:mg/kg|mg|g/day|g|ug/ml|µm|um|mmol/l))", text, re.I)
    route = next((r for r in ("oral", "intravenous", "iv", "intraperitoneal", "subcutaneous", "topical", "inhalation") if r in low), "Not specified")
    species = next((s for s in ("human", "humans", "mouse", "mice", "rat", "rats", "rabbit", "dog") if s in low), "Not specified")
    dur_m = re.search(r"(\d+\s*(?:hours?|hrs?|days?|weeks?|months?))", text, re.I)
    endpoint = next((e for e in ("ld50", "hepatotoxicity", "nephrotoxicity", "cardiotoxicity", "gastrointestinal bleeding", "liver injury", "reye's syndrome", "mortality") if e in low), "Not specified")
    exposure = "acute" if "acute" in low or "overdose" in low else ("chronic" if "chronic" in low or "long-term" in low else "Not specified")
    return {
        "dose": dose_m.group(1) if dose_m else "Not specified",
        "exposure": exposure,
        "route": route,
        "species": species,
        "duration": dur_m.group(1) if dur_m else "Not specified",
        "endpoint": endpoint,
    }


def extract_toxicity_contexts(
    compound_name: str,
    compound_data: dict[str, Any] | None,
    dailymed_data: dict[str, Any] | None = None,
) -> list[ToxicityContext]:
    """Preserve hazard/label findings without inferring experimental conditions from them."""
    contexts: list[ToxicityContext] = []
    if compound_data and compound_data.get("found"):
        cid = compound_data.get("cid")
        url = f"{compound_data.get('pubchem_url', '')}#section=Safety-and-Hazards"
        seen_findings: set[tuple[str, str]] = set()
        for note in (compound_data.get("safety_notes") or [])[:4]:
            finding = " ".join(str(note).split())[:400]
            identity = (f"pubchem:{cid}".casefold(), finding.casefold())
            if identity in seen_findings:
                continue
            seen_findings.add(identity)
            contexts.append(
                ToxicityContext(
                    compound_name=compound_name,
                    finding=finding,
                    source_id=f"PubChem CID {cid}",
                    source_url=url,
                    context_type="REGULATORY_HAZARD",
                )
            )
    if dailymed_data and dailymed_data.get("label_status") == "AVAILABLE":
        warnings_txt = (dailymed_data.get("sections") or {}).get("WARNINGS")
        if warnings_txt:
            finding = " ".join(str(warnings_txt).split())[:400]
            source_id = f"DailyMed SPL {dailymed_data.get('setid')}"
            identity = (source_id.casefold(), finding.casefold())
            if not any(
                (item.source_id.casefold(), item.finding.casefold()) == identity
                for item in contexts
            ):
                contexts.append(
                    ToxicityContext(
                        compound_name=compound_name,
                        finding=finding,
                        source_id=source_id,
                        source_url=str(dailymed_data.get("source_url") or ""),
                        context_type="REGULATORY_LABEL",
                    )
                )
    return contexts
