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
    return {"summary": "The passage reports a finding [E1].", "claims": [{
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
        self.assertEqual(result.raw_response["model"], raw["model"])
        self.assertEqual(result.raw_response["agent2_generation_diagnostics"]["attempts"][0]["raw_content"], json.dumps(output()))
        sent = json.loads(client.chat.call_args.args[1][1]["content"])
        self.assertEqual(sent["evidence"][0]["ref"], "E1")
        self.assertEqual(client.chat.call_args.kwargs["num_ctx"], 6144)
        self.assertEqual(client.chat.call_args.kwargs["max_tokens"], -1)
        schema = client.chat.call_args.kwargs["format"]
        claim_schema = schema["properties"]["claims"]["items"]["properties"]
        self.assertEqual(claim_schema["evidence_refs"]["items"]["enum"], ["E1"])
        self.assertIn("evidence_refs", schema["properties"]["claims"]["items"]["required"])
        self.assertEqual(schema["properties"]["summary"]["maxLength"], 1200)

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

    def test_malformed_json_recovers_once_then_returns_audited_evidence_gap(self):
        client = Mock()
        client.chat.return_value = SimpleNamespace(model=CHEMLLM_MODEL, content="not json", raw={})
        result = ChemistryPharmacologyAgent(client).interpret("question", EVIDENCE)
        self.assertEqual(result.status, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.structured_summary["model_output_state"], "INVALID_AFTER_REPAIR")
        self.assertEqual(len(result.raw_response["agent2_generation_diagnostics"]["attempts"]), 2)
        self.assertIn("invalid", result.structured_summary["model_output_failure"].lower())
        self.assertEqual(result.raw_content, "not json")
        self.assertNotEqual(
            json.loads(client.chat.call_args_list[0].args[1][1]["content"]),
            json.loads(client.chat.call_args_list[1].args[1][1]["content"]),
        )

    def test_truncated_output_fails_closed_and_keeps_raw_response(self):
        client = Mock()
        raw = {"done": True, "done_reason": "length"}
        client.chat.side_effect = [
            SimpleNamespace(model=CHEMLLM_MODEL, content="{", raw=raw),
            SimpleNamespace(model=CHEMLLM_MODEL, content="{", raw=raw),
        ]
        result = ChemistryPharmacologyAgent(client).interpret("question", EVIDENCE)
        self.assertEqual(result.status, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.raw_response["done_reason"], "length")
        self.assertEqual(len(result.raw_response["agent2_generation_diagnostics"]["attempts"]), 2)
        self.assertEqual(result.raw_content, "{")
        self.assertEqual(result.raw_response["agent2_generation_diagnostics"]["failure_reason"], "ChemLLM output was truncated before completion.")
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
        self.assertEqual(first_call.kwargs["max_tokens"], -1)
        self.assertEqual(retry_call.kwargs["max_tokens"], -1)
        self.assertEqual(first_call.kwargs["num_ctx"], retry_call.kwargs["num_ctx"])
        self.assertIn("validation_errors", json.loads(retry_call.args[1][1]["content"]))
        self.assertNotIn("source_title", str(json.loads(retry_call.args[1][1]["content"])))
        self.assertIn("agent2_generation_diagnostics", result.raw_response)
        self.assertEqual(len(result.raw_response["agent2_generation_diagnostics"]["attempts"]), 2)

    def test_duplicate_evidence_refs_are_retried_and_never_accepted(self):
        payload = output(["E1", "E1"])
        client = Mock()
        client.chat.return_value = SimpleNamespace(model=CHEMLLM_MODEL, content=json.dumps(payload), raw={"done": True})
        result = ChemistryPharmacologyAgent(client).interpret("question", EVIDENCE)
        self.assertEqual(result.status, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.claims, [])
        self.assertIn("repeats an evidence ref", result.structured_summary["model_output_failure"])

    def test_semantically_invalid_model_text_is_repaired_once(self):
        malformed = output()
        malformed["claims"][0]["text"] = "The SAR analysi...<|im_start|>assistant</im_start|> {"
        malformed["claims"][0]["uncertainty"] = "The SAR analysi...<|im_end|> </im_start|> {"
        valid_empty = {"summary": "The supplied passage does not establish the requested effect.", "claims": []}
        client = Mock()
        client.chat.side_effect = [
            SimpleNamespace(model=CHEMLLM_MODEL, content=json.dumps(malformed), raw={"done": True}),
            SimpleNamespace(model=CHEMLLM_MODEL, content=json.dumps(valid_empty), raw={"done": True}),
        ]
        result = ChemistryPharmacologyAgent(client).interpret("What does this passage say?", EVIDENCE)
        # The model's own output was unusable; Agent 2 now reports only verbatim sentences from the supplied evidence
        # (or, when none qualifies, an evidence gap). Either way no model text reaches the claims.
        self.assertIn(result.status, {"COMPLETED", "INSUFFICIENT_EVIDENCE"})
        if result.status == "COMPLETED":
            self.assertEqual(result.structured_summary["generation_mode"], "EXTRACTIVE_FROM_AGENT1_EVIDENCE")
            self.assertTrue(all(c["generation_mode"] == "EXTRACTIVE_FROM_AGENT1_EVIDENCE" for c in result.claims))
        else:
            self.assertEqual(result.structured_summary["model_output_state"], "VALID_EMPTY_CLAIMS")
        self.assertEqual(client.chat.call_count, 2)
        first = result.raw_response["agent2_generation_diagnostics"]["attempts"][0]
        self.assertEqual(first["validation"], "SEMANTIC_INVALID")
        self.assertTrue(any("control-token" in error for error in first["validation_errors"]))
        repair = json.loads(client.chat.call_args_list[1].args[1][1]["content"])
        self.assertIn("validation_errors", repair)

    def test_unknown_citation_and_uncited_factual_claim_are_never_accepted(self):
        for ids in (["E99"], []):
            client = Mock()
            client.chat.return_value = SimpleNamespace(model=CHEMLLM_MODEL, content=json.dumps(output(ids)), raw={})
            result = ChemistryPharmacologyAgent(client).interpret("question", EVIDENCE)
            self.assertEqual(result.status, "INSUFFICIENT_EVIDENCE")
            self.assertEqual(result.claims, [])

    def test_ollama_failure_propagates(self):
        client = Mock()
        client.chat.side_effect = OllamaUnavailable("service unavailable")
        with self.assertRaises(OllamaUnavailable):
            ChemistryPharmacologyAgent(client).interpret("question", EVIDENCE)

    def test_unknown_claim_may_report_absent_coverage(self):
        unknown = {"summary": "The supplied text does not address this.", "claims": [{
            "text": "The supplied text does not address this.", "claim_type": "unknown",
            "explanation": "Not present in supplied passages.", "evidence_refs": [],
            "uncertainty": "No evidence supplied.", "requires_verification": True,
        }]}
        client = Mock()
        client.chat.return_value = SimpleNamespace(model=CHEMLLM_MODEL, content=json.dumps(unknown), raw={})
        result = ChemistryPharmacologyAgent(client).interpret("question", EVIDENCE)
        self.assertEqual(result.claims[0]["claim_type"], "unknown")

    def test_valid_empty_claim_array_is_not_malformed_or_retried(self):
        client = Mock()
        response = {"summary": "The retrieved passages do not answer the requested question.", "claims": []}
        client.chat.return_value = SimpleNamespace(model=CHEMLLM_MODEL, content=json.dumps(response), raw={"done": True, "done_reason": "stop"})
        result = ChemistryPharmacologyAgent(client).interpret("question", EVIDENCE)
        self.assertEqual(result.status, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.claims, [])
        self.assertEqual(client.chat.call_count, 1)
        self.assertEqual(result.raw_response["agent2_generation_diagnostics"]["attempts"][0]["validation"], "VALID_EMPTY")
        self.assertEqual(result.structured_summary["model_output_state"], "VALID_EMPTY_CLAIMS")

    def test_valid_empty_claims_do_not_turn_objective_into_fallback_finding(self):
        client = Mock()
        client.chat.return_value = SimpleNamespace(
            model=CHEMLLM_MODEL,
            content=json.dumps({"summary": "Objective only; no result established.", "claims": []}),
            raw={"done": True},
        )
        evidence = [{
            **EVIDENCE[0],
            "text": "OBJECTIVE: Determine whether Device A changes throughput. "
                    "BACKGROUND: Device A is widely used in industrial testing.",
        }]
        result = ChemistryPharmacologyAgent(client).interpret("Did Device A improve throughput?", evidence)
        self.assertEqual(result.status, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.claims, [])
        self.assertEqual(result.structured_summary["model_output_state"], "VALID_EMPTY_CLAIMS")
        self.assertNotEqual(result.structured_summary.get("generation_mode"), "EXTRACTIVE_FROM_AGENT1_EVIDENCE")

    def test_agent2_refuses_cross_run_packages_and_unlisted_evidence(self):
        client = Mock()
        package = SimpleNamespace(
            run_id="run-current", router_extraction={}, direct_studies=[],
            individual_compound_studies=[], related_studies=[
                SimpleNamespace(record_id="ev-1", run_id="run-current")
            ], kg_guided_studies=[],
        )
        agent = ChemistryPharmacologyAgent(client)
        with self.assertRaisesRegex(ValueError, "different research run"):
            agent.interpret("question", EVIDENCE, evidence_package=package, run_id="run-other")

        package = SimpleNamespace(
            run_id="run-current", router_extraction={}, direct_studies=[],
            individual_compound_studies=[], related_studies=[
                SimpleNamespace(record_id="ev-from-another-package", run_id="run-current")
            ], kg_guided_studies=[],
        )
        result = agent.interpret("question", EVIDENCE, evidence_package=package, run_id="run-current")
        self.assertEqual(result.status, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result.claims, [])
        client.chat.assert_not_called()

        empty_package = SimpleNamespace(
            run_id="run-current", router_extraction={}, direct_studies=[],
            individual_compound_studies=[], related_studies=[], kg_guided_studies=[],
        )
        empty_result = agent.interpret(
            "question", EVIDENCE, evidence_package=empty_package, run_id="run-current",
        )
        self.assertEqual(empty_result.status, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(empty_result.claims, [])
        client.chat.assert_not_called()

    def test_invalid_citation_is_repaired_before_any_claim_is_accepted(self):
        client = Mock()
        bad = output(["E99"])
        good = output(["E1"])
        client.chat.side_effect = [
            SimpleNamespace(model=CHEMLLM_MODEL, content=json.dumps(bad), raw={"done": True}),
            SimpleNamespace(model=CHEMLLM_MODEL, content=json.dumps(good), raw={"done": True}),
        ]
        result = ChemistryPharmacologyAgent(client).interpret("What does this passage say?", EVIDENCE)
        self.assertEqual(result.status, "COMPLETED")
        self.assertEqual(result.claims[0]["evidence_ids"], ["ev-1"])
        self.assertIn("unsupported evidence refs", result.raw_response["agent2_generation_diagnostics"]["attempts"][0]["validation_errors"][0])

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
