"""On-demand checks of local files, Ollama tags and two literature endpoints."""

from pathlib import Path
from datetime import datetime, timezone
from html import escape
import time
from typing import Any
import requests
import streamlit as st
from ui.theme import render_status_pill
from agents.ollama_client import CHEMLLM_MODEL as CHEM_MODEL, JUDGE_MODEL, OLLAMA_BASE_URL as OLLAMA_HOST


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = PROJECT_ROOT / "data" / "research" / "paracetamol"


def check_corpus_availability() -> dict[str, Any]:
    """Inspect local research corpus files."""
    start = time.perf_counter()
    if not CORPUS_DIR.exists():
        return {
            "status": "SKIPPED",
            "latency_ms": round((time.perf_counter() - start) * 1000),
            "message": "Optional corpus absent. Live retrieval uses provider records.",
        }

    files = list(CORPUS_DIR.glob("**/*"))
    data_files = [f for f in files if f.is_file() and not f.name.startswith(".")]
    latency = round((time.perf_counter() - start) * 1000)

    return {
        "status": "COMPLETED" if len(data_files) > 0 else "NEEDS_ATTENTION",
        "latency_ms": latency,
        "message": f"Found {len(data_files)} local files. Contents were not validated.",
        "count": len(data_files),
    }


def check_ollama_and_models() -> dict[str, Any]:
    """Query local Ollama instance for API status and model weights."""
    start = time.perf_counter()
    try:
        res = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=3.0)
        latency = round((time.perf_counter() - start) * 1000)
        if res.status_code != 200:
            return {
                "server_status": "FAILED",
                "chem_model": "FAILED",
                "judge_model": "FAILED",
                "latency_ms": latency,
                "error": f"HTTP {res.status_code}",
            }

        payload = res.json()
        models = [m.get("name", "") for m in payload.get("models", [])]

        has_chem = CHEM_MODEL in models
        has_judge = JUDGE_MODEL in models

        return {
            "server_status": "COMPLETED",
            "chem_model": "COMPLETED" if has_chem else "FAILED",
            "judge_model": "COMPLETED" if has_judge else "FAILED",
            "latency_ms": latency,
            "installed_models": models,
        }
    except Exception as exc:
        latency = round((time.perf_counter() - start) * 1000)
        return {
            "server_status": "FAILED",
            "chem_model": "FAILED",
            "judge_model": "FAILED",
            "latency_ms": latency,
            "error": type(exc).__name__,
        }


def check_pubmed_connectivity() -> dict[str, Any]:
    """Send a lightweight probe to NCBI E-utilities."""
    start = time.perf_counter()
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {"db": "pubmed", "term": "paracetamol", "retmode": "json", "retmax": 1}
    headers = {"User-Agent": "COSIN-Scientific-Research-Platform/1.0"}

    try:
        res = requests.get(url, params=params, headers=headers, timeout=4.0)
        latency = round((time.perf_counter() - start) * 1000)
        if res.status_code == 200:
            return {"status": "COMPLETED", "latency_ms": latency, "message": "Responded HTTP 200 OK"}
        return {"status": "NEEDS_ATTENTION", "latency_ms": latency, "message": f"HTTP {res.status_code}"}
    except Exception as exc:
        latency = round((time.perf_counter() - start) * 1000)
        return {"status": "FAILED", "latency_ms": latency, "message": f"Network Error: {type(exc).__name__}"}


def check_europe_pmc_connectivity() -> dict[str, Any]:
    """Send a lightweight probe to Europe PMC REST API."""
    start = time.perf_counter()
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {"query": "paracetamol", "format": "json", "pageSize": 1}
    headers = {"User-Agent": "COSIN-Scientific-Research-Platform/1.0"}

    try:
        res = requests.get(url, params=params, headers=headers, timeout=4.0)
        latency = round((time.perf_counter() - start) * 1000)
        if res.status_code == 200:
            return {"status": "COMPLETED", "latency_ms": latency, "message": "Responded HTTP 200 OK"}
        return {"status": "NEEDS_ATTENTION", "latency_ms": latency, "message": f"HTTP {res.status_code}"}
    except Exception as exc:
        latency = round((time.perf_counter() - start) * 1000)
        return {"status": "FAILED", "latency_ms": latency, "message": f"Network Error: {type(exc).__name__}"}


def render_system_status_page() -> None:
    """Render the live diagnostics page."""
    st.markdown("### System Diagnostics & Connectivity")
    st.caption("Checks Ollama model tags and HTTP connectivity to PubMed and Europe PMC. "
               "This page does not run inference or test PubChem, DailyMed or FDA IID.")

    if st.button("Run Live Diagnostics Probe", type="primary"):
        with st.spinner("Checking installed models and literature endpoints..."):
            st.session_state["diagnostic_snapshot"] = (
                check_corpus_availability(), check_ollama_and_models(),
                check_pubmed_connectivity(), check_europe_pmc_connectivity(),
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
    snapshot = st.session_state.get("diagnostic_snapshot")
    if not snapshot:
        st.info("No checks have run in this session.")
        return
    corpus_res, ollama_res, pubmed_res, epmc_res, checked_at = snapshot
    st.caption(f"Last checked {checked_at}. Results are retained until you repeat the probe.")
    st.markdown("#### Local Services and Installed Models")
    missing = ("Exact model tag absent" if ollama_res["server_status"] == "COMPLETED"
               else "Model installation could not be checked")

    services = [
        {
            "name": "Optional local research corpus",
            "desc": "Paracetamol file inventory",
            "status": corpus_res["status"],
            "latency": f"{corpus_res['latency_ms']} ms",
            "details": corpus_res["message"],
        },
        {
            "name": "Ollama Inference Engine",
            "desc": "Configured Ollama tags endpoint",
            "status": ollama_res["server_status"],
            "latency": f"{ollama_res['latency_ms']} ms",
            "details": f"Active with {len(ollama_res.get('installed_models', []))} installed model(s)" if ollama_res["server_status"] == "COMPLETED" else ollama_res.get("error", "Offline"),
        },
        {
            "name": "ChemLLM Model Weights",
            "desc": f"Exact target: {escape(CHEM_MODEL)}",
            "status": ollama_res["chem_model"],
            "latency": "Not measured",
            "details": "Installed" if ollama_res["chem_model"] == "COMPLETED" else missing,
        },
        {
            "name": "Scientific Judge Model",
            "desc": f"Exact target: {escape(JUDGE_MODEL)}",
            "status": ollama_res["judge_model"],
            "latency": "Not measured",
            "details": "Installed" if ollama_res["judge_model"] == "COMPLETED" else missing,
        },
    ]

    for s in services:
        st.markdown(
            f"""
            <div class="cosin-card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <div style="font-weight: 600; font-size: 0.95rem; color: #1A202C;">{s['name']}</div>
                        <div style="font-size: 0.8125rem; color: #5A6A80; margin-top: 0.15rem;">{s['desc']}</div>
                        <div style="font-size: 0.8rem; color: #2D3748; margin-top: 0.35rem;">
                            <strong>Probe Result:</strong> {s['details']} &nbsp;•&nbsp; <strong>Latency:</strong> {s['latency']}
                        </div>
                    </div>
                    <div>{render_status_pill(s['status'])}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### External Literature Repositories (Agent 3 Connectors)")

    ext_services = [
        {
            "name": "NCBI PubMed E-utilities",
            "desc": "National Center for Biotechnology Information REST API (Abstract & Metadata Search)",
            "status": pubmed_res["status"],
            "latency": f"{pubmed_res['latency_ms']} ms",
            "details": pubmed_res["message"],
        },
        {
            "name": "Europe PMC REST API",
            "desc": "European Bioinformatics Institute (EMBL-EBI) open life sciences literature search",
            "status": epmc_res["status"],
            "latency": f"{epmc_res['latency_ms']} ms",
            "details": epmc_res["message"],
        },
    ]

    for s in ext_services:
        st.markdown(
            f"""
            <div class="cosin-card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <div style="font-weight: 600; font-size: 0.95rem; color: #1A202C;">{s['name']}</div>
                        <div style="font-size: 0.8125rem; color: #5A6A80; margin-top: 0.15rem;">{s['desc']}</div>
                        <div style="font-size: 0.8rem; color: #2D3748; margin-top: 0.35rem;">
                            <strong>Probe Result:</strong> {s['details']} &nbsp;•&nbsp; <strong>Latency:</strong> {s['latency']}
                        </div>
                    </div>
                    <div>{render_status_pill(s['status'])}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

