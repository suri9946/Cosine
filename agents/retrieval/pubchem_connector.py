"""PubChem PUG REST and PUG-View connector with in-memory LRU caching."""

from __future__ import annotations

import base64
import logging
import os
from functools import lru_cache
from typing import Any
from urllib.parse import quote

import requests

from agents.retrieval.source_record import SourceRecord, make_source_record

logger = logging.getLogger(__name__)

PUG_REST_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
PUG_VIEW_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view"
DEFAULT_TIMEOUT = (10, 25)
USER_AGENT = "COSIN/2.0 (Scientific Drug Research Platform)"

PROPERTY_FIELDS = (
    "MolecularFormula,MolecularWeight,IUPACName,"
    "CanonicalSMILES,IsomericSMILES,ConnectivitySMILES,"
    "XLogP,TPSA,HBondDonorCount,HBondAcceptorCount"
)


def _get_json(url: str) -> dict[str, Any] | None:
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=DEFAULT_TIMEOUT,
        )
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, dict) else None
    except Exception as exc:
        logger.warning("PubChem JSON request failed for %s: %s", url, exc)
        return None


def _get_bytes(url: str) -> bytes | None:
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=DEFAULT_TIMEOUT,
        )
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.content or None
    except Exception as exc:
        logger.warning("PubChem binary request failed for %s: %s", url, exc)
        return None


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


@lru_cache(maxsize=int(os.getenv("PUBCHEM_CACHE_SIZE", "128")))
def _lookup_compound_cached(normalized_name: str) -> dict[str, Any]:
    if not normalized_name:
        return {"found": False, "compound_name": "", "error": "Empty compound name"}

    encoded = quote(normalized_name)
    cid_payload = _get_json(f"{PUG_REST_BASE}/compound/name/{encoded}/cids/JSON")
    cids = (cid_payload or {}).get("IdentifierList", {}).get("CID", [])
    if not cids:
        return {
            "found": False,
            "compound_name": normalized_name,
            "cid": None,
            "error": f"Compound '{normalized_name}' not found in PubChem",
        }

    cid = int(cids[0])
    props_payload = _get_json(f"{PUG_REST_BASE}/compound/cid/{cid}/property/{PROPERTY_FIELDS}/JSON")
    props_list = (props_payload or {}).get("PropertyTable", {}).get("Properties", [])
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
    png_bytes = _get_bytes(f"{PUG_REST_BASE}/compound/cid/{cid}/PNG")
    png_b64 = base64.b64encode(png_bytes).decode("ascii") if png_bytes else None

    # Fetch top synonyms for Agent 3 query expansion
    syn_payload = _get_json(f"{PUG_REST_BASE}/compound/cid/{cid}/synonyms/JSON")
    syn_info = (syn_payload or {}).get("InformationList", {}).get("Information", [])
    synonyms = list(syn_info[0].get("Synonym", []))[:10] if syn_info else []

    # Fetch PUG-View pharmacology & safety summaries
    pharm_payload = _get_json(
        f"{PUG_VIEW_BASE}/data/compound/{cid}/JSON?heading=Pharmacology+and+Biochemistry"
    )
    pharm_notes: list[str] = []
    if pharm_payload:
        _extract_pug_view_strings(pharm_payload, pharm_notes, limit=5)

    safety_payload = _get_json(
        f"{PUG_VIEW_BASE}/data/compound/{cid}/JSON?heading=Safety+and+Hazards"
    )
    safety_notes: list[str] = []
    if safety_payload:
        _extract_pug_view_strings(safety_payload, safety_notes, limit=4)

    return {
        "found": True,
        "compound_name": normalized_name,
        "cid": cid,
        "pubchem_url": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}",
        "molecular_formula": props.get("MolecularFormula"),
        "molecular_weight": mw,
        "iupac_name": props.get("IUPACName"),
        "canonical_smiles": smiles,
        "isomeric_smiles": props.get("IsomericSMILES"),
        "xlogp": props.get("XLogP"),
        "tpsa": props.get("TPSA"),
        "hbond_donor_count": props.get("HBondDonorCount"),
        "hbond_acceptor_count": props.get("HBondAcceptorCount"),
        "synonyms": synonyms,
        "pharmacology_notes": pharm_notes,
        "safety_notes": safety_notes,
        "structure_png_b64": png_b64,
    }


def lookup_compound(compound_name: str) -> dict[str, Any]:
    """Look up compound properties, structure PNG, synonyms, and annotations in PubChem."""
    return dict(_lookup_compound_cached((compound_name or "").strip().lower()))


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
