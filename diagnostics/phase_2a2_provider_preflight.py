"""Bounded provider connectivity check using COSIN's project Python environment.

This is a transport/response-format diagnostic only. It does not retrieve or
save scientific evidence and does not run benchmark cases or local models.
"""

from __future__ import annotations

import json
import platform
import socket
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env", override=False)

from agents.literature_verification_agent import EUROPE_PMC, NCBI_EUTILS  # noqa: E402
from agents.retrieval.dailymed_connector import DAILYMED_BASE  # noqa: E402
from agents.retrieval.fda_inactive_ingredients import FDA_IID_URL  # noqa: E402
from agents.retrieval.pubchem_connector import PUG_REST_BASE, USER_AGENT  # noqa: E402

TIMEOUT = (5, 15)
REQUEST_GAP_SECONDS = 0.5
OUTPUT_DIR = ROOT / "reports" / "phase_2a2_local_validation"


def _dns(host: str) -> dict[str, Any]:
    try:
        addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        return {"resolved": bool(addresses), "address_count": len(addresses), "error_class": None}
    except OSError as exc:
        return {"resolved": False, "address_count": 0, "error_class": type(exc).__name__}


def _shape(provider: str, payload: Any) -> tuple[bool, int | None]:
    if not isinstance(payload, dict):
        return False, None
    if provider == "PubChem":
        ids = (payload.get("IdentifierList") or {}).get("CID")
        return isinstance(ids, list), len(ids) if isinstance(ids, list) else None
    if provider == "PubMed":
        ids = ((payload.get("esearchresult") or {}).get("idlist"))
        count = ((payload.get("esearchresult") or {}).get("count"))
        return isinstance(ids, list) and count is not None, len(ids) if isinstance(ids, list) else None
    if provider == "Europe PMC":
        records = ((payload.get("resultList") or {}).get("result"))
        return isinstance(records, list), len(records) if isinstance(records, list) else None
    if provider == "DailyMed":
        records = payload.get("data")
        return isinstance(records, list), len(records) if isinstance(records, list) else None
    return True, None


def _probe(session: requests.Session, provider: str, host: str, method: str, url: str,
           params: dict[str, str] | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    result: dict[str, Any] = {
        "provider": provider, "host": host, "dns": _dns(host), "method": method,
        "status": "NOT_TESTED", "http_status": None, "latency_ms": None,
        "response_format_valid": None, "records_returned": None,
        "exception_class": None, "failure_category": None,
    }
    try:
        response = session.request(method, url, params=params, timeout=TIMEOUT, allow_redirects=True)
        result["http_status"] = int(response.status_code)
        if response.status_code == 429:
            result.update(status="RATE_LIMITED", failure_category="PROVIDER_RATE_LIMIT")
        elif response.status_code in {401, 403}:
            result.update(status="AUTH_OR_POLICY_ERROR", failure_category="HTTP_AUTH_OR_POLICY")
        elif not 200 <= response.status_code < 300:
            result.update(status="HTTP_ERROR", failure_category="HTTP_RESPONSE_ERROR")
        elif method == "HEAD":
            result.update(status="CONNECTED", response_format_valid="NOT_APPLICABLE_HEAD")
        else:
            try:
                payload = response.json()
            except (ValueError, requests.JSONDecodeError):
                result.update(status="INVALID_RESPONSE", failure_category="INVALID_JSON")
            else:
                valid, count = _shape(provider, payload)
                result["response_format_valid"] = valid
                result["records_returned"] = count
                if not valid:
                    result.update(status="INVALID_RESPONSE", failure_category="UNEXPECTED_JSON_SHAPE")
                elif count == 0:
                    result["status"] = "CONNECTED_EMPTY"
                else:
                    result["status"] = "CONNECTED"
    except requests.exceptions.ProxyError as exc:
        result.update(status="NETWORK_ERROR", failure_category="PROXY_ERROR", exception_class=type(exc).__name__)
    except requests.exceptions.SSLError as exc:
        result.update(status="TLS_ERROR", failure_category="TLS_OR_CERTIFICATE", exception_class=type(exc).__name__)
    except requests.exceptions.Timeout as exc:
        result.update(status="TIMEOUT", failure_category="NETWORK_TIMEOUT", exception_class=type(exc).__name__)
    except requests.exceptions.ConnectionError as exc:
        result.update(status="NETWORK_ERROR", failure_category="CONNECTION_ERROR", exception_class=type(exc).__name__)
    except requests.RequestException as exc:
        result.update(status="REQUEST_ERROR", failure_category="REQUEST_EXCEPTION", exception_class=type(exc).__name__)
    except Exception as exc:
        result.update(status="APPLICATION_ERROR", failure_category="APPLICATION_EXCEPTION", exception_class=type(exc).__name__)
    finally:
        result["latency_ms"] = round((time.perf_counter() - started) * 1000)
    return result


def run_preflight() -> dict[str, Any]:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    checks = []
    probes = [
        ("PubChem", "pubchem.ncbi.nlm.nih.gov", "GET",
         f"{PUG_REST_BASE}/compound/name/aspirin/cids/JSON", None),
        ("PubMed", "eutils.ncbi.nlm.nih.gov", "GET", f"{NCBI_EUTILS}/esearch.fcgi",
         {"db": "pubmed", "term": "aspirin", "retmax": "1", "retmode": "json", "tool": "COSIN_2A2_preflight"}),
        ("Europe PMC", "www.ebi.ac.uk", "GET", f"{EUROPE_PMC}/search",
         {"query": "aspirin", "format": "json", "resultType": "core", "pageSize": "1"}),
        ("DailyMed", "dailymed.nlm.nih.gov", "GET", f"{DAILYMED_BASE}/spls.json",
         {"drug_name": "aspirin", "pagesize": "1"}),
        ("FDA IID", "www.fda.gov", "HEAD", FDA_IID_URL, None),
    ]
    for index, (provider, host, method, url, params) in enumerate(probes):
        if index:
            time.sleep(REQUEST_GAP_SECONDS)
        checks.append(_probe(session, provider, host, method, url, params))
    session.close()
    core = [item for item in checks if item["provider"] != "FDA IID"]
    core_connected = all(item["status"] in {"CONNECTED", "CONNECTED_EMPTY"} for item in core)
    fda = next(item for item in checks if item["provider"] == "FDA IID")
    return {
        "schema_version": "cosin.phase-2a2-provider-preflight.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "requests": {"version": requests.__version__, "trust_env": session.trust_env,
                     "tls_verification": "DEFAULT_ENABLED", "ncbi_api_key_used": False},
        "request_policy": {"one_request_per_provider": True, "retries": 0,
                            "spacing_seconds": REQUEST_GAP_SECONDS,
                            "scope": "Connectivity and response format only; no evidence retained."},
        "core_provider_connectivity_confirmed": core_connected,
        "fda_iid_status": fda["status"],
        "checks": checks,
    }


def main() -> int:
    report = run_preflight()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = OUTPUT_DIR / f"provider_connectivity_{stamp}_{uuid.uuid4().hex[:8]}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved sanitized connectivity report: {path.relative_to(ROOT)}")
    if not report["core_provider_connectivity_confirmed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
