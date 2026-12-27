"""MCP stdio server: protocol handshake, tool contract and failure reporting.

No test here calls a model or a live provider; the pipeline entry points are patched.
"""
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mcp_server


def request(method, params=None, request_id=1):
    message = {"jsonrpc": "2.0", "method": method}
    if request_id is not None:
        message["id"] = request_id
    if params is not None:
        message["params"] = params
    return mcp_server.handle(message)


class Handshake(unittest.TestCase):
    def test_initialize_reports_tool_capability_and_server_identity(self):
        result = request("initialize", {"protocolVersion": "2025-06-18"})["result"]
        self.assertEqual(result["protocolVersion"], "2025-06-18")
        self.assertIn("tools", result["capabilities"])
        self.assertEqual(result["serverInfo"]["name"], "cosin")

    def test_initialize_falls_back_to_a_default_protocol_version(self):
        result = request("initialize", {})["result"]
        self.assertEqual(result["protocolVersion"], mcp_server.DEFAULT_PROTOCOL_VERSION)

    def test_initialized_notification_gets_no_response(self):
        self.assertIsNone(mcp_server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))

    def test_ping_is_answered(self):
        self.assertEqual(request("ping")["result"], {})

    def test_unknown_method_is_a_jsonrpc_error(self):
        self.assertEqual(request("does/not/exist")["error"]["code"], mcp_server.METHOD_NOT_FOUND)

    def test_non_jsonrpc_message_is_rejected(self):
        self.assertEqual(mcp_server.handle({"method": "initialize"})["error"]["code"], mcp_server.INVALID_REQUEST)


class ToolContract(unittest.TestCase):
    def test_every_tool_declares_a_usable_schema(self):
        tools = request("tools/list")["result"]["tools"]
        self.assertEqual({t["name"] for t in tools},
                         {"cosin_compound_identity", "cosin_check_drug_claim", "cosin_find_evidence"})
        for tool in tools:
            with self.subTest(tool=tool["name"]):
                self.assertTrue(tool["description"].strip())
                self.assertEqual(tool["inputSchema"]["type"], "object")
                self.assertTrue(tool["inputSchema"]["required"])
                self.assertNotIn("handler", tool)  # handlers must never be serialized

    def test_long_running_tools_say_so_in_their_description(self):
        tools = {t["name"]: t["description"] for t in request("tools/list")["result"]["tools"]}
        self.assertIn("minutes", tools["cosin_check_drug_claim"].lower())
        self.assertIn("seconds", tools["cosin_compound_identity"].lower())


class CompoundIdentityTool(unittest.TestCase):
    def test_returns_identity_with_a_resolvable_source_url(self):
        record = {"found": True, "cid": 4091, "molecular_formula": "C4H11N5", "molecular_weight": 129.16,
                  "canonical_smiles": "CN(C)C(=N)N=C(N)N", "inchikey": "XZWYZXLIPXDOLR-UHFFFAOYSA-N",
                  "iupac_name": "x"}
        with patch("agents.retrieval.pubchem_connector.lookup_compound", return_value=record):
            result = request("tools/call", {"name": "cosin_compound_identity",
                                            "arguments": {"compound_name": "metformin"}})["result"]
        self.assertFalse(result["isError"])
        payload = json.loads(result["content"][0]["text"])
        self.assertEqual(payload["molecular_formula"], "C4H11N5")
        self.assertEqual(payload["source_url"], "https://pubchem.ncbi.nlm.nih.gov/compound/4091")

    def test_missing_compound_is_not_reported_as_absence_of_the_compound(self):
        with patch("agents.retrieval.pubchem_connector.lookup_compound",
                   return_value={"found": False, "status": "NOT_FOUND"}):
            result = request("tools/call", {"name": "cosin_compound_identity",
                                            "arguments": {"compound_name": "Zendolimab-7X"}})["result"]
        payload = json.loads(result["content"][0]["text"])
        self.assertFalse(payload["found"])
        self.assertIn("not evidence", payload["note"])

    def test_missing_argument_is_reported_as_a_tool_error(self):
        result = request("tools/call", {"name": "cosin_compound_identity", "arguments": {}})["result"]
        self.assertTrue(result["isError"])
        self.assertIn("compound_name", result["content"][0]["text"])

    def test_unknown_tool_is_an_error_not_a_crash(self):
        result = request("tools/call", {"name": "nope", "arguments": {}})["result"]
        self.assertTrue(result["isError"])

    def test_provider_failure_surfaces_as_a_tool_error(self):
        with patch("agents.retrieval.pubchem_connector.lookup_compound", side_effect=RuntimeError("network down")):
            result = request("tools/call", {"name": "cosin_compound_identity",
                                            "arguments": {"compound_name": "aspirin"}})["result"]
        self.assertTrue(result["isError"])
        self.assertIn("network down", result["content"][0]["text"])


class ClaimCheckingTool(unittest.TestCase):
    def _run(self, claims, evidence):
        return SimpleNamespace(
            request_id="run-1", status="NEEDS_REVISION", scientific_verdict="PARTIALLY_SUPPORTED",
            relevance_score=100, decision_score=50, evidence_validation_score=82, answer_relevance_score=83,
            answer="summary", evidence=evidence, source_status={"pubmed": "AVAILABLE"},
            interpretation=SimpleNamespace(claims=claims))

    def test_claims_carry_their_source_urls(self):
        evidence = [{"evidence_id": "e1", "source_title": "Trial", "provider": "pubmed",
                     "source_url": "https://pubmed.ncbi.nlm.nih.gov/1/", "relevance_category": "EXACT_DIRECT_EVIDENCE"}]
        claims = [{"claim_id": "a2-1", "text": "Aspirin reduced events.", "evidence_ids": ["e1"],
                   "evidence_directness": "direct", "generation_mode": "EXTRACTIVE_FROM_AGENT1_EVIDENCE"}]
        with patch.object(mcp_server, "_run_pipeline", return_value=self._run(claims, evidence)):
            result = request("tools/call", {"name": "cosin_check_drug_claim",
                                            "arguments": {"claim": "Does aspirin reduce events?"}})["result"]
        payload = json.loads(result["content"][0]["text"])
        self.assertFalse(payload["abstained"])
        self.assertEqual(payload["scores"]["relevance_score"], 100)
        self.assertEqual(payload["claims"][0]["sources"], ["https://pubmed.ncbi.nlm.nih.gov/1/"])
        self.assertEqual(payload["run_id"], "run-1")

    def test_abstention_is_explicit_and_not_read_as_disproof(self):
        with patch.object(mcp_server, "_run_pipeline", return_value=self._run([], [])):
            result = request("tools/call", {"name": "cosin_check_drug_claim",
                                            "arguments": {"claim": "Does lemon juice cure cancer?"}})["result"]
        payload = json.loads(result["content"][0]["text"])
        self.assertTrue(payload["abstained"])
        self.assertEqual(payload["claims"], [])
        self.assertIn("not evidence that the claim is false", payload["interpretation_note"])

    def test_find_evidence_returns_records_without_interpretation(self):
        evidence = [{"evidence_id": "e1", "source_title": "Trial", "provider": "pubmed",
                     "source_url": "https://example.test/1", "relevance_category": "EXACT_DIRECT_EVIDENCE"}]
        with patch.object(mcp_server, "_run_pipeline", return_value=self._run([], evidence)):
            result = request("tools/call", {"name": "cosin_find_evidence",
                                            "arguments": {"question": "aspirin"}})["result"]
        payload = json.loads(result["content"][0]["text"])
        self.assertEqual(payload["evidence_count"], 1)
        self.assertNotIn("claims", payload)


class StdioLoop(unittest.TestCase):
    def test_serve_answers_requests_and_skips_notifications(self):
        stdin = io.StringIO(
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) + "\n"
        )
        stdout = io.StringIO()
        mcp_server.serve(stdin, stdout)
        lines = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
        self.assertEqual([m["id"] for m in lines], [1, 2])

    def test_malformed_json_gets_a_parse_error_and_the_loop_survives(self):
        stdin = io.StringIO("{not json\n" + json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}) + "\n")
        stdout = io.StringIO()
        mcp_server.serve(stdin, stdout)
        lines = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
        self.assertEqual(lines[0]["error"]["code"], mcp_server.PARSE_ERROR)
        self.assertEqual(lines[1]["id"], 9)


if __name__ == "__main__":
    unittest.main()
