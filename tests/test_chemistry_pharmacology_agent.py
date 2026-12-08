import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from agents.chemistry_pharmacology_agent import Agent2OutputInvalid, ChemistryPharmacologyAgent
from agents.ollama_client import CHEMLLM_MODEL, OllamaUnavailable


EVIDENCE = [{"evidence_id": "ev-1", "source_id": "src-1", "source_title": "Example",
            "source_url": "https://example.test", "page": 3, "section": "Mechanism",
            "text": "The supplied passage states a limited finding about paracetamol."}]


def output(evidence_ids=None):
    return {"answer": "The passage reports a finding.", "claims": [{
        "text": "The passage reports a finding.", "claim_type": "finding",
        "explanation": "This wording follows the supplied text.",
        "evidence_refs": evidence_ids if evidence_ids is not None else ["E1"],
        "uncertainty": "Limited to this source.", "requires_verification": True,
    }]}


class Agent2Tests(unittest.TestCase):
    def test_valid_claim_is_typed_and_raw_response_preserved(self):
        raw = {"model": CHEMLLM_MODEL, "done": True}
        client = Mock()
        client.chat.return_value = SimpleNamespace(model=CHEMLLM_MODEL, content=json.dumps(output()), raw=raw)
        result = ChemistryPharmacologyAgent(client).interpret("What does this passage say?", EVIDENCE)
        self.assertEqual(result.status, "COMPLETED")
        self.assertEqual(result.claims[0]["evidence_ids"], ["ev-1"])
        self.assertEqual(result.raw_response, raw)
        sent = json.loads(client.chat.call_args.args[1][1]["content"])
        self.assertEqual(sent["evidence"][0]["ref"], "E1")
        self.assertEqual(client.chat.call_args.kwargs["num_ctx"], 6144)
        schema = client.chat.call_args.kwargs["format"]
        claim_schema = schema["properties"]["claims"]["items"]["properties"]
        self.assertEqual(claim_schema["evidence_ref"]["enum"], ["E1"])
        self.assertNotIn("evidence_refs", claim_schema)

    def test_exact_duplicate_claims_are_collapsed(self):
        payload = output() | {"claims": [output()["claims"][0], output()["claims"][0]]}
        client = Mock()
        client.chat.return_value = SimpleNamespace(model=CHEMLLM_MODEL, content=json.dumps(payload), raw={})
        result = ChemistryPharmacologyAgent(client).interpret("What does this passage say?", EVIDENCE)
        self.assertEqual(len(result.claims), 1)
        self.assertTrue(any("duplicate" in warning for warning in result.warnings))
        self.assertEqual(result.claims[0]["evidence_ids"], ["ev-1"])

    def test_duplicate_claim_text_merges_distinct_source_attribution(self):
        evidence = EVIDENCE + [{
            **EVIDENCE[0], "evidence_id": "ev-2", "source_id": "src-2",
            "text": "A second supplied passage states the same limited finding about paracetamol.",
        }]
        claims = [output(["E1"])["claims"][0], output(["E2"])["claims"][0]]
        for claim in claims:
            claim["text"] = "The paracetamol passage reports a limited finding."
        client = Mock()
        client.chat.return_value = SimpleNamespace(
            model=CHEMLLM_MODEL,
            content=json.dumps(output() | {"answer": claims[0]["text"], "claims": claims}), raw={},
        )
        result = ChemistryPharmacologyAgent(client).interpret(
            "What do the passages say about paracetamol?", evidence,
        )
        self.assertEqual(len(result.claims), 1)
        self.assertEqual(result.claims[0]["evidence_ids"], ["ev-1", "ev-2"])

    def test_empty_evidence_skips_model(self):
        client = Mock()
        result = ChemistryPharmacologyAgent(client).interpret("question", [])
        self.assertEqual(result.status, "INSUFFICIENT_EVIDENCE")
        client.chat.assert_not_called()

    def test_malformed_json_fails_closed(self):
        client = Mock()
        client.chat.return_value = SimpleNamespace(model=CHEMLLM_MODEL, content="not json", raw={})
        with self.assertRaises(Agent2OutputInvalid):
            ChemistryPharmacologyAgent(client).interpret("question", EVIDENCE)

    def test_truncated_output_fails_closed_and_keeps_raw_response(self):
        client = Mock()
        raw = {"done": True, "done_reason": "length"}
        client.chat.side_effect = [
            SimpleNamespace(model=CHEMLLM_MODEL, content="{", raw=raw),
            SimpleNamespace(model=CHEMLLM_MODEL, content="{", raw=raw),
        ]
        with self.assertRaises(Agent2OutputInvalid) as caught:
            ChemistryPharmacologyAgent(client).interpret("question", EVIDENCE)
        self.assertEqual(caught.exception.raw_response["done_reason"], "length")
        self.assertEqual(len(caught.exception.raw_response["agent2_generation_diagnostics"]["attempts"]), 2)
        self.assertEqual(caught.exception.raw_content, "{")
        self.assertEqual(client.chat.call_count, 2)

    def test_truncated_output_recovers_once_with_bounded_request_and_same_evidence(self):
        client = Mock()
        incomplete = SimpleNamespace(
            model=CHEMLLM_MODEL, content="{", raw={"done": True, "done_reason": "length", "eval_count": 1400},
        )
        complete_raw = {"done": True, "done_reason": "stop", "eval_count": 180}
        complete = SimpleNamespace(model=CHEMLLM_MODEL, content=json.dumps(output()), raw=complete_raw)
        client.chat.side_effect = [incomplete, complete]

        result = ChemistryPharmacologyAgent(client).interpret("What does this passage say?", EVIDENCE)

        self.assertEqual(result.claims[0]["evidence_ids"], ["ev-1"])
        self.assertEqual(client.chat.call_count, 2)
        first_call, retry_call = client.chat.call_args_list
        self.assertEqual(first_call.kwargs["max_tokens"], 1400)
        self.assertEqual(retry_call.kwargs["max_tokens"], 1800)
        self.assertEqual(first_call.kwargs["num_ctx"], retry_call.kwargs["num_ctx"])
        self.assertEqual(
            json.loads(first_call.args[1][1]["content"])["evidence"],
            json.loads(retry_call.args[1][1]["content"])["evidence"],
        )
        self.assertIn("agent2_generation_diagnostics", result.raw_response)
        self.assertEqual(len(result.raw_response["agent2_generation_diagnostics"]["attempts"]), 2)

    def test_duplicate_evidence_refs_fail_closed(self):
        payload = output(["E1", "E1"])
        client = Mock()
        client.chat.return_value = SimpleNamespace(model=CHEMLLM_MODEL, content=json.dumps(payload), raw={"done": True})
        with self.assertRaises(Agent2OutputInvalid):
            ChemistryPharmacologyAgent(client).interpret("question", EVIDENCE)

    def test_unknown_citation_and_uncited_factual_claim_fail_closed(self):
        for ids in (["E99"], []):
            client = Mock()
            client.chat.return_value = SimpleNamespace(model=CHEMLLM_MODEL, content=json.dumps(output(ids)), raw={})
            with self.assertRaises(Agent2OutputInvalid):
                ChemistryPharmacologyAgent(client).interpret("question", EVIDENCE)

    def test_ollama_failure_propagates(self):
        client = Mock()
        client.chat.side_effect = OllamaUnavailable("service unavailable")
        with self.assertRaises(OllamaUnavailable):
            ChemistryPharmacologyAgent(client).interpret("question", EVIDENCE)

    def test_unknown_claim_may_report_absent_coverage(self):
        unknown = {"answer": "The supplied text does not address this.", "claims": [{
            "text": "The supplied text does not address this.", "claim_type": "unknown",
            "explanation": "Not present in supplied passages.", "evidence_refs": [],
            "uncertainty": "No evidence supplied.", "requires_verification": True,
        }]}
        client = Mock()
        client.chat.return_value = SimpleNamespace(model=CHEMLLM_MODEL, content=json.dumps(unknown), raw={})
        result = ChemistryPharmacologyAgent(client).interpret("question", EVIDENCE)
        self.assertEqual(result.claims[0]["claim_type"], "unknown")

    def test_conflicting_source_claim_can_cite_both_and_request_verification(self):
        evidence = EVIDENCE + [{**EVIDENCE[0], "evidence_id": "ev-2", "source_id": "src-2",
                                "text": "A second source reports a different interpretation."}]
        conflicting = output(["E1", "E2"])
        conflicting["claims"][0]["claim_type"] = "interpretation"
        conflicting["claims"][0]["requires_verification"] = True
        client = Mock()
        client.chat.return_value = SimpleNamespace(model=CHEMLLM_MODEL,
            content=json.dumps(conflicting), raw={"done": True})
        result = ChemistryPharmacologyAgent(client).interpret("Compare sources", evidence)
        self.assertEqual(result.claims[0]["evidence_ids"], ["ev-1", "ev-2"])
        self.assertTrue(result.claims[0]["requires_verification"])


if __name__ == "__main__":
    unittest.main()
