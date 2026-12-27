"""FDA Inactive Ingredients Database (IID) connector with on-demand CSV caching."""

from __future__ import annotations

import csv
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import requests

from agents.retrieval.source_record import SourceRecord, make_source_record

logger = logging.getLogger(__name__)

# Current FDA Inactive Ingredients Database download link, verified from the
# official FDA download page on 2026-12-26. Recheck quarterly when FDA updates IID.
FDA_IID_URL = "https://www.fda.gov/media/195788/download?attachment="
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "fda_inactive_ingredients.csv"
DEFAULT_TIMEOUT = (10, 30)
USER_AGENT = "COSIN/2.0 (Scientific Drug Research Platform)"


def ensure_iid_dataset(cache_path: Path = CACHE_PATH) -> Path | None:
    """Return local path to FDA IID CSV, downloading on demand if absent."""
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(
            FDA_IID_URL,
            headers={"User-Agent": USER_AGENT},
            timeout=DEFAULT_TIMEOUT,
        )
        resp.raise_for_status()
        cache_path.write_bytes(resp.content)
        return cache_path
    except Exception as exc:
        logger.warning("Failed to download FDA Inactive Ingredients dataset: %s", type(exc).__name__)
        return None


@lru_cache(maxsize=1)
def _load_iid_rows(path_str: str) -> list[dict[str, str]]:
    path = Path(path_str)
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            return list(csv.DictReader(handle))
    except Exception as exc:
        logger.warning("Failed to parse FDA IID CSV %s: %s", path.name, type(exc).__name__)
        return []


def _normalize_iid_row(row: dict[str, str]) -> dict[str, str]:
    """Normalize FDA's published headers and older cached header variants."""
    ingredient = (
        row.get("INGREDIENT_NAME") or row.get("Ingredient Name")
        or row.get("Inactive Ingredient") or ""
    ).strip()
    route = (row.get("ROUTE") or row.get("Route") or "").strip()
    dosage = (row.get("DOSAGE_FORM") or row.get("Dosage Form") or "").strip()
    potency = (
        row.get("POTENCY_AMOUNT") or row.get("Maximum Potency per Unit Dose")
        or row.get("Potency Amount") or ""
    ).strip()
    unit = (row.get("POTENCY_UNIT") or row.get("Potency Unit") or "").strip()
    return {
        "ingredient": ingredient,
        "route": route,
        "dosage_form": dosage,
        "max_potency": f"{potency} {unit}".strip(),
    }


def search_inactive_ingredients(query_terms: list[str], limit: int = 8) -> dict[str, Any]:
    """Search FDA Inactive Ingredients records matching excipient or route terms."""
    terms = [t.strip().lower() for t in (query_terms or []) if t and len(t.strip()) >= 3]
    if not terms:
        return {"status": "UNAVAILABLE", "matches": [], "message": "No excipient search terms provided."}

    path = ensure_iid_dataset()
    if not path:
        return {
            "status": "ERROR",
            "matches": [],
            "message": "FDA Inactive Ingredients dataset unavailable offline or download failed.",
        }

    rows = _load_iid_rows(str(path))
    matches: list[dict[str, str]] = []
    for row in rows:
        normalized = _normalize_iid_row(row)
        ingredient = normalized["ingredient"]
        route = normalized["route"]
        dosage = normalized["dosage_form"]
        haystack = f"{ingredient} {route} {dosage}".lower()
        if any(term in haystack for term in terms):
            matches.append(normalized)
            if len(matches) >= limit:
                break

    if not matches:
        return {
            "status": "UNAVAILABLE",
            "matches": [],
            "message": "No matching inactive ingredients found in FDA IID.",
        }

    return {"status": "AVAILABLE", "matches": matches, "message": f"Found {len(matches)} FDA IID record(s)."}


def fda_iid_to_source_records(iid_result: dict[str, Any], compound_name: str) -> list[SourceRecord]:
    """Convert FDA IID search results into normalized SourceRecord entries."""
    if not iid_result or iid_result.get("status") != "AVAILABLE":
        return []

    matches = iid_result.get("matches") or []
    if not matches:
        return []

    lines = [
        f"{m['ingredient']} (Route: {m['route'] or 'N/A'}, Form: {m['dosage_form'] or 'N/A'}, Max: {m['max_potency'] or 'N/A'})"
        for m in matches[:6]
    ]
    return [
        make_source_record(
            provider="fda_inactive",
            source_url="https://www.accessdata.fda.gov/scripts/cder/iig/index.cfm",
            title=f"FDA Inactive Ingredients Database Matches ({len(matches)})",
            content="; ".join(lines),
            compound_name=compound_name,
            metadata={"match_count": len(matches)},
        )
    ]
