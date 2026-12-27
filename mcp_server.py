"""COSIN as an MCP server, so a frontier model can use it to check drug claims against real sources.

Claude or ChatGPT answer fluently from memory; neither can tell you whether a drug claim is actually
supported, nor show you the paper. COSIN can. Exposing it over MCP makes it the verification layer those
models call, rather than a competitor to them.

Transport is the MCP stdio transport: newline-delimited JSON-RPC 2.0 on stdin/stdout. It is implemented with
the standard library only, so the audited environment gains no dependency.

Run it directly:

    .venv312\\Scripts\\python.exe mcp_server.py

Every tool result carries resolvable source URLs and the COSIN run id, so any answer built on it can be
audited back to the evidence COSIN actually retrieved.
"""

from __future__ import annotations

import json
import sys
import traceback
from typing import Any, Callable, Mapping

SERVER_NAME = "cosin"
SERVER_VERSION = "1.0.0"
DEFAULT_PROTOCOL_VERSION = "2025-06-18"

# JSON-RPC 2.0 error codes used here.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INTERNAL_ERROR = -32603


# ---------------------------------------------------------------------------- tools
def _compound_identity(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """PubChem identity for one compound. Seconds, no model call."""
    name = str(arguments.get("compound_name") or "").strip()
    if not name:
        raise ValueError("compound_name is required")
    from agents.retrieval.pubchem_connector import lookup_compound

    data = lookup_compound(name)
    if not data.get("found"):
        return {"compound_name": name, "found": False,
                "status": data.get("status", "NOT_FOUND"),
                "note": "No PubChem record was found. This is not evidence that the compound does not exist."}
    cid = data.get("cid")
    return {
        "compound_name": name, "found": True, "pubchem_cid": cid,
        "molecular_formula": data.get("molecular_formula"),
        "molecular_weight": data.get("molecular_weight"),
        "canonical_smiles": data.get("canonical_smiles"),
        "inchikey": data.get("inchikey"),
        "iupac_name": data.get("iupac_name"),
        "source_url": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}" if cid else None,
        "source": "PubChem", "retrieved_live": True,
    }


def _run_pipeline(question: str) -> Any:
    from agents.orchestrator import ResearchOrchestrator

    if not question.strip():
        raise ValueError("question is required")
    return ResearchOrchestrator().run(question)


def _evidence_rows(run: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in (getattr(run, "evidence", None) or []):
        item = record if isinstance(record, Mapping) else {}
        rows.append({
            "evidence_id": item.get("evidence_id") or item.get("record_id"),
            "title": item.get("source_title") or item.get("title"),
            "provider": item.get("provider"),
            "source_url": item.get("source_url"),
            "relevance": item.get("relevance_category"),
            "stance": item.get("stance"),
        })
    return rows


def _check_drug_claim(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Full COSIN assessment of a claim or question. Minutes, not seconds."""
    question = str(arguments.get("claim") or arguments.get("question") or "")
    run = _run_pipeline(question)
    interpretation = getattr(run, "interpretation", None)
    claims = list(getattr(interpretation, "claims", []) or []) if interpretation else []
    evidence = {row["evidence_id"]: row for row in _evidence_rows(run) if row.get("evidence_id")}
    return {
        "run_id": getattr(run, "request_id", None),
        "question": question,
        "status": getattr(run, "status", None),
        "scientific_verdict": getattr(run, "scientific_verdict", None),
        "scores": {
            "relevance_score": getattr(run, "relevance_score", None),
            "decision_score": getattr(run, "decision_score", None),
            "evidence_validation_score": getattr(run, "evidence_validation_score", None),
            "answer_relevance_score": getattr(run, "answer_relevance_score", None),
        },
        "answer": getattr(run, "answer", "") or None,
        "claims": [{
            "claim_id": claim.get("claim_id"),
            "text": claim.get("text"),
            "evidence_ids": claim.get("evidence_ids", []),
            "sources": [evidence.get(eid, {}).get("source_url") for eid in claim.get("evidence_ids", [])],
            "directness": claim.get("evidence_directness"),
            "generation_mode": claim.get("generation_mode"),
        } for claim in claims],
        "evidence_count": len(evidence),
        "abstained": not claims,
        "interpretation_note": (
            "COSIN abstained: no retrieved record supports a claim answering this question. An abstention is "
            "not evidence that the claim is false." if not claims else
            "Every claim above is grounded in a record COSIN retrieved in this run; follow the source URLs to check it."
        ),
        "caveat": "Operational evidence indicators, not clinical advice and not a probability of truth.",
    }


def _find_evidence(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """The source records COSIN retrieves for a question, with no model interpretation. Minutes."""
    question = str(arguments.get("question") or "")
    run = _run_pipeline(question)
    rows = _evidence_rows(run)
    return {
        "run_id": getattr(run, "request_id", None),
        "question": question,
        "evidence_count": len(rows),
        "records": rows,
        "providers": getattr(run, "source_status", None) or {},
        "caveat": "Retrieval returns candidate records. A record being retrieved does not establish a claim.",
    }


TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "cosin_compound_identity",
        "description": ("Look up a compound's verified chemical identity in PubChem: molecular formula, "
                        "molecular weight, CID, SMILES, InChIKey. Use this instead of recalling a formula "
                        "from memory. Returns in seconds."),
        "inputSchema": {
            "type": "object",
            "properties": {"compound_name": {"type": "string", "description": "Drug or compound name, e.g. metformin"}},
            "required": ["compound_name"],
        },
        "handler": _compound_identity,
    },
    {
        "name": "cosin_check_drug_claim",
        "description": ("Check a drug or pharmacology claim against live literature. Runs the full COSIN "
                        "pipeline: retrieval, evidence-grounded interpretation, independent verification and "
                        "scoring. Returns a verdict, RS/DS/EVS/ARS scores and claims with source URLs, or an "
                        "explicit abstention when the evidence does not support an answer. Long-running: "
                        "expect several minutes."),
        "inputSchema": {
            "type": "object",
            "properties": {"claim": {"type": "string", "description": "The claim or question to check"}},
            "required": ["claim"],
        },
        "handler": _check_drug_claim,
    },
    {
        "name": "cosin_find_evidence",
        "description": ("Retrieve and classify source records for a drug research question without model "
                        "interpretation. Returns records with providers, relevance categories and resolvable "
                        "URLs. Long-running: expect a few minutes."),
        "inputSchema": {
            "type": "object",
            "properties": {"question": {"type": "string", "description": "The research question"}},
            "required": ["question"],
        },
        "handler": _find_evidence,
    },
)

_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    tool["name"]: tool["handler"] for tool in TOOLS
}


def tool_definitions() -> list[dict[str, Any]]:
    """The tool list as sent to a client: the handler is internal and never serialized."""
    return [{key: value for key, value in tool.items() if key != "handler"} for tool in TOOLS]


# ---------------------------------------------------------------------------- protocol
def _result(request_id: Any, payload: Mapping[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": dict(payload)}


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _call_tool(params: Mapping[str, Any]) -> dict[str, Any]:
    name = str(params.get("name") or "")
    handler = _HANDLERS.get(name)
    if handler is None:
        return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}
    arguments = params.get("arguments") or {}
    if not isinstance(arguments, Mapping):
        return {"content": [{"type": "text", "text": "arguments must be an object"}], "isError": True}
    try:
        payload = handler(arguments)
    except Exception as exc:
        # A failed lookup is reported to the model as a tool error, never as an empty success.
        return {"content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}], "isError": True}
    return {"content": [{"type": "text", "text": json.dumps(payload, indent=1, default=str)}], "isError": False}


def handle(message: Mapping[str, Any]) -> dict[str, Any] | None:
    """Handle one JSON-RPC message. Returns the response, or None for a notification."""
    if not isinstance(message, Mapping) or message.get("jsonrpc") != "2.0":
        return _error(None, INVALID_REQUEST, "Expected a JSON-RPC 2.0 message")
    method = message.get("method")
    request_id = message.get("id")
    is_notification = "id" not in message
    params = message.get("params") or {}
    if not isinstance(params, Mapping):
        return None if is_notification else _error(request_id, INVALID_REQUEST, "params must be an object")

    if method == "initialize":
        requested = params.get("protocolVersion")
        return _result(request_id, {
            "protocolVersion": requested if isinstance(requested, str) and requested else DEFAULT_PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
        })
    if method == "tools/list":
        return _result(request_id, {"tools": tool_definitions()})
    if method == "tools/call":
        return _result(request_id, _call_tool(params))
    if method == "ping":
        return _result(request_id, {})
    if is_notification:
        return None  # notifications/initialized, cancellations and anything else are simply accepted
    return _error(request_id, METHOD_NOT_FOUND, f"Unknown method: {method}")


def serve(stdin: Any = None, stdout: Any = None) -> None:
    """Read newline-delimited JSON-RPC from stdin and write responses to stdout."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            response: dict[str, Any] | None = _error(None, PARSE_ERROR, "Invalid JSON")
        else:
            try:
                response = handle(message)
            except Exception:
                print(traceback.format_exc(), file=sys.stderr, flush=True)
                request_id = message.get("id") if isinstance(message, Mapping) else None
                response = _error(request_id, INTERNAL_ERROR, "Internal server error")
        if response is not None:
            stdout.write(json.dumps(response) + "\n")
            stdout.flush()


if __name__ == "__main__":
    serve()
