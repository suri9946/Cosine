import json
import unittest
from types import SimpleNamespace
from unittest.mock import DEFAULT, Mock

from agents.contracts import Agent4Input
from agents.judge_agent import ClaimJudgment, JudgeAgent, JudgeOutputInvalid, RSComponentAssessment, compare_agent1_agent3
from agents.ollama_client import JUDGE_MODEL, OllamaUnavailable
from agents.retrieval.source_record import EvidencePackage, make_source_record


EVIDENCE = [
    {"evidence_id": "ev-1", "run_id": "run-1", "retrieval_agent": "agent1", "provider": "PubMed", "source_id": "src-1",
     "source_title": "Local source", "source_url": "https://example.test", "page": 4,
     "text": "Retrieved experimental passage about the tested compound and measured endpoint."},
    {"evidence_id": "a3-1", "run_id": "run-1", "retrieval_agent": "agent3", "retrieval_path": "CLAIM",
     "source_title": "Independent source", "abstract": "Independent experimental result for the tested compound."},
]


def verification(status="COMPLETED", provider_errors=None, records=True):
    item_status = "RECORDS_FOUND" if records else "NO_RECORDS"
    return SimpleNamespace(status=status, run_id="run-1", claims=[SimpleNamespace(
        claim_id="a2-1", status=item_status,
        records=[{"evidence_id": "a3-1", "run_id": "run-1", "retrieval_agent": "agent3", "abstract": "Independent result."}] if records else [],
        provider_errors=provider_errors or {},
    )])


def response(outcome="SUPPORTED", evidence_ids=None, audit_status="PASS"):
    rel = {
        "SUPPORTED": "RELEVANT_SUPPORTING",
        "PARTIALLY_SUPPORTED": "RELEVANT_SUPPORTING",
        "MIXED_EVIDENCE": "RELEVANT_SUPPORTING",
        "CONTRADICTED": "RELEVANT_CONTRADICTORY",
        "NEUTRAL": "RELEVANT_NEUTRAL",
        "INSUFFICIENT_EVIDENCE": "UNRELATED",
        "NOT_EVALUABLE": "UNRELATED",
        "VERIFICATION_UNAVAILABLE": "UNRELATED",
    }[outcome]
    relations = [{"evidence_id": "ev-1", "relation": rel, "rationale": "This passage bears on the claim."}]
    if outcome == "MIXED_EVIDENCE":
        relations.append({"evidence_id": "a3-1", "relation": "RELEVANT_CONTRADICTORY", "rationale": "A separate result conflicts."})
    if outcome == "CONTRADICTED":
        # Use the independent source as the cited contradictory finding.
        relations = [{"evidence_id": "a3-1", "relation": "RELEVANT_CONTRADICTORY", "rationale": "The independent result conflicts."}]
    audit_items = []
    for audit_id in (
        "compound_identity", "modification_or_combination", "experimental_endpoint",
        "experimental_model_species", "study_type", "measured_outcomes", "conclusion_scope",
    ):
        status = "NOT_APPLICABLE" if audit_id == "modification_or_combination" else audit_status
        audit_items.append({
            "audit_item": audit_id,
            "expected": "The requested study detail",
            "observed": "The detail reported in the cited source",
            "evidence_ids": [] if status == "NOT_APPLICABLE" else ["ev-1"],
            "rationale": "Outside the requested scope." if status == "NOT_APPLICABLE" else "Compared with the original source passage.",
            "status": status,
        })
    return {
        "claims": [{
            "claim_id": "a2-1", "scientific_outcome": outcome,
            "rationale": "The source relation supports this assessment.",
            "evidence_ids": evidence_ids if evidence_ids is not None else (
                ["ev-1", "a3-1"] if outcome == "MIXED_EVIDENCE" else
                ["a3-1"] if outcome == "CONTRADICTED" else ["ev-1"]
            ),
            "evidence_relations": relations,
        }],
        "rs_components": {component_id: {
            "value": 4, "evidence_ids": ["ev-1"],
            "rationale": "The source provides relevant information for this component.",
            "assessment_status": "ASSESSED",
        } for component_id in (
            "objective_endpoint", "compound_identity", "modification_combination", "target_pathway",
            "model_species_conditions", "measured_outcome", "claim_finding_correspondence",
        )},
        "scientific_audit": audit_items,
        "answer": "A supported statement.",
    }


class JudgeTests(unittest.TestCase):
    def evaluate(self, client, *, outcome="SUPPORTED", claim_type="finding", refs=None, verify=None, audit_status="PASS"):
        claim = {"claim_id": "a2-1", "text": "A supported statement.", "claim_type": claim_type,
                 "evidence_ids": refs if refs is not None else ["ev-1"]}
        if client.chat._mock_return_value is DEFAULT and not client.chat.side_effect:
            client.chat.return_value = SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(response(outcome, audit_status=audit_status)), raw={"done": True})
        return JudgeAgent(client).evaluate("question", EVIDENCE, SimpleNamespace(status="COMPLETED", claims=[claim]), verify or verification())

    def test_current_handoff_requires_both_cited_and_distinct_agent3_support(self):
        client = Mock()
        payload = response()
        claim = {"claim_id": "a2-1", "text": "A supported statement.", "claim_type": "finding",
                 "evidence_ids": ["ev-1"]}
        findings = verification()
        check = {"claim_id": "a2-1", "status": "GROUNDED_IN_AGENT1_EVIDENCE"}
        findings.agent1_evidence_checks = [check]
        handoff = SimpleNamespace(agent3_findings=findings, agent2_claims=[claim])
        def evaluate():
            client.chat.return_value = SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(payload), raw={"done": True})
            return JudgeAgent(client)._evaluate_once(
                "question", EVIDENCE, {"claims": [claim]}, findings,
                evidence_package_context={"require_source_comparison": True,
                                          "agent1_vs_agent3_comparison": compare_agent1_agent3(handoff)})
        with self.assertRaisesRegex(JudgeOutputInvalid, "Incomplete Agent 1"):
            evaluate()
        row = payload["claims"][0]
        row["evidence_ids"].append("a3-1")
        row["evidence_relations"].append({"evidence_id": "a3-1", "relation": "RELEVANT_SUPPORTING",
                                          "rationale": "The second source supports the statement."})
        record = findings.claims[0].records[0]
        record["rediscovered_agent1_source"] = True
        findings.claims[0].supporting_records = [record]
        comparison = compare_agent1_agent3(handoff)["claims"][0]
        self.assertEqual(comparison["agent3_independent_record_ids"], [])
        self.assertEqual(comparison["agent3_supporting"], 0)
        with self.assertRaisesRegex(JudgeOutputInvalid, "independently retrieved"):
            evaluate()
        record["rediscovered_agent1_source"] = False
        self.assertEqual(evaluate().status, "APPROVED")
        check["status"] = "PARTIALLY_GROUNDED"
        with self.assertRaisesRegex(JudgeOutputInvalid, "grounding"):
            evaluate()

    def test_judge_sees_verbatim_claim_near_end_of_long_passage(self):
        client = Mock()
        client.chat.return_value = SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(response()), raw={})
        claim = {"claim_id": "a2-1", "text": "A supported statement.", "claim_type": "finding",
                 "evidence_ids": ["ev-1"]}
        source = {**EVIDENCE[0], "text": "Context. " * 500 + claim["text"]}
        JudgeAgent(client).evaluate("question", [source, EVIDENCE[1]], {"claims": [claim]}, verification())
        prompt = json.loads(client.chat.call_args.args[1][1]["content"])
        excerpt = next(item for item in prompt["local_evidence"] if item["evidence_id"] == "ev-1")
        self.assertGreater(excerpt["excerpt_start"], 0)
        self.assertIn(claim["text"], excerpt["text"])
        self.assertTrue(excerpt["excerpt_truncated"])

    def test_duplicate_publication_cannot_supply_an_independent_contradiction(self):
        client = Mock()
        payload = response("CONTRADICTED", evidence_ids=["ev-1", "a3-1"])
        payload["claims"][0]["evidence_relations"].append({
            "evidence_id": "ev-1", "relation": "RELEVANT_NEUTRAL", "rationale": "Cited source."})
        client.chat.return_value = SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(payload), raw={})
        claim = {"claim_id": "a2-1", "text": "Statement in the cited report.", "claim_type": "finding",
                 "evidence_ids": ["ev-1"]}
        verified = verification()
        verified.claims[0].records[0]["rediscovered_agent1_source"] = True
        handoff = SimpleNamespace(agent3_findings=verified, agent2_claims=[claim])
        records = [EVIDENCE[0], {**EVIDENCE[1], "abstract": "Background. " * 400 + claim["text"]},
                   {"evidence_id": "extra", "text": "Context only."}]
        with self.assertRaisesRegex(JudgeOutputInvalid, "distinct independently retrieved publication"):
            JudgeAgent(client)._evaluate_once(
                "question", records, {"claims": [claim]}, verified,
                evidence_package_context={"require_source_comparison": True,
                                          "agent1_vs_agent3_comparison": compare_agent1_agent3(handoff)})
        schema = client.chat.call_args.kwargs["format"]["properties"]["claims"]["items"]["properties"]
        for key in ("evidence_ids", "evidence_relations"):
            self.assertEqual(schema[key]["minItems"], 2)
            self.assertEqual(schema[key]["maxItems"], 2)
        self.assertEqual(schema["evidence_ids"]["items"]["enum"], ["ev-1", "a3-1"])
        prompt = json.loads(client.chat.call_args.args[1][1]["content"])
        repeated = next(r for r in prompt["local_evidence"] if r["evidence_id"] == "a3-1")
        self.assertIn(claim["text"], repeated["text"])

    def test_validated_supported_claim_and_audit_can_approve(self):
        client = Mock()
        raw = {"model": JUDGE_MODEL, "done": True}
        client.chat.return_value = SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(response()), raw=raw)
        result = self.evaluate(client)
        self.assertEqual(result.status, "APPROVED")
        self.assertEqual(result.answer, "A supported statement.")
        self.assertEqual(result.raw_response, raw)
        self.assertEqual(len(result.scientific_audit), 7)
        self.assertEqual(len(result.rs_components), 7)

    def test_partial_and_mixed_are_distinct_and_mixed_blocks_approval(self):
        client = Mock()
        client.chat.return_value = SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(response("MIXED_EVIDENCE")), raw={})
        result = self.evaluate(client, outcome="MIXED_EVIDENCE")
        self.assertEqual(result.status, "NEEDS_MORE_EVIDENCE")
        self.assertEqual(result.claims[0].scientific_outcome, "MIXED_EVIDENCE")

    def test_mandatory_audit_failure_blocks_approval(self):
        client = Mock()
        payload = response(audit_status="PASS")
        payload["scientific_audit"][0]["status"] = "FAIL"
        client.chat.return_value = SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(payload), raw={})
        result = self.evaluate(client)
        self.assertNotEqual(result.status, "APPROVED")
        self.assertIn("compound_identity", result.evidence_gaps)

    def test_metadata_only_record_cannot_pass_the_original_study_audit(self):
        client = Mock()
        client.chat.return_value = SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(response()), raw={})
        claim = {"claim_id": "a2-1", "text": "A supported statement.", "claim_type": "finding", "evidence_ids": ["ev-1"]}
        metadata = [{"evidence_id": "ev-1", "provider": "PubMed", "source_title": "Study title", "text": "Study title"}]
        result = JudgeAgent(client).evaluate("question", metadata, SimpleNamespace(status="COMPLETED", claims=[claim]), verification())
        self.assertNotEqual(result.status, "APPROVED")
        self.assertTrue(any("metadata-only" in reason for reason in result.reasons))

    def test_requested_fluorination_requires_source_text_documenting_fluorination(self):
        client = Mock()
        payload = response()
        modification_check = next(item for item in payload["scientific_audit"] if item["audit_item"] == "modification_or_combination")
        modification_check.update(status="PASS", evidence_ids=["ev-1"], rationale="The study tested the proposed change.")
        client.chat.return_value = SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(payload), raw={})
        claim = {"claim_id": "a2-1", "text": "Fluorinated aspirin improves activity.", "claim_type": "finding", "evidence_ids": ["ev-1"]}
        result = JudgeAgent(client).evaluate(
            "Does adding fluorine to aspirin improve activity?", EVIDENCE,
            SimpleNamespace(status="COMPLETED", claims=[claim]), verification(), compound_name="aspirin",
        )
        self.assertNotEqual(result.status, "APPROVED")
        self.assertTrue(any("modification" in reason for reason in result.reasons))

    def test_external_provider_failure_prevents_full_approval(self):
        client = Mock()
        client.chat.return_value = SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(response()), raw={})
        result = self.evaluate(client, verify=verification("PARTIAL", {"PubMed": "Timeout"}))
        self.assertEqual(result.status, "NEEDS_MORE_EVIDENCE")

    def test_unknown_claim_reference_is_rejected_before_model(self):
        client = Mock()
        result = self.evaluate(client, refs=["invented"])
        self.assertEqual(result.status, "NEEDS_REVISION")
        client.chat.assert_not_called()

    def test_cited_source_after_evidence_limit_is_preserved(self):
        client = Mock()
        evidence = [{"evidence_id": f"ev-{index}", "provider": "PubMed", "text": "Other experimental evidence passage."} for index in range(10)]
        evidence.append({"evidence_id": "ev-cited", "provider": "PubMed", "text": "Cited original experimental passage."})
        claim = {"claim_id": "a2-1", "text": "Claim", "claim_type": "finding", "evidence_ids": ["ev-cited"]}
        payload = response()
        payload["claims"][0]["evidence_ids"] = ["ev-cited"]
        payload["claims"][0]["evidence_relations"] = [{"evidence_id": "ev-cited", "relation": "RELEVANT_SUPPORTING", "rationale": "Direct source."}]
        for component in payload["rs_components"].values():
            component["evidence_ids"] = ["ev-cited"]
        for audit in payload["scientific_audit"]:
            if audit["status"] != "NOT_APPLICABLE":
                audit["evidence_ids"] = ["ev-cited"]
        client.chat.return_value = SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(payload), raw={})
        result = JudgeAgent(client, max_evidence=2).evaluate("question", evidence,
            SimpleNamespace(status="COMPLETED", claims=[claim]), verification())
        self.assertEqual(result.status, "APPROVED")
        prompt = json.loads(client.chat.call_args.args[1][1]["content"])
        self.assertIn("ev-cited", prompt["allowed_evidence_ids"])

    def test_multiple_claims_are_adjudicated_in_bounded_independent_calls(self):
        client = Mock()
        first = response()
        second = response()
        second["claims"][0]["claim_id"] = "a2-2"
        client.chat.side_effect = [
            SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(first), raw={"claim": "a2-1"}),
            SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(second), raw={"claim": "a2-2"}),
        ]
        claims = [
            {"claim_id": "a2-1", "text": "A supported statement.", "claim_type": "finding", "evidence_ids": ["ev-1"]},
            {"claim_id": "a2-2", "text": "A second supported statement.", "claim_type": "finding", "evidence_ids": ["ev-1"]},
        ]
        verification_claims = [SimpleNamespace(
            claim_id=claim_id, status="RECORDS_FOUND",
            records=[{"evidence_id": "a3-1", "run_id": "run-1", "retrieval_agent": "agent3", "abstract": "Independent result."}],
            provider_errors={},
        ) for claim_id in ("a2-1", "a2-2")]
        verification_result = SimpleNamespace(
            status="COMPLETED", run_id="run-1", claims=verification_claims,
            claim_searches=verification_claims, counter_evidence_searches=[],
            original_hypothesis_search=SimpleNamespace(records=[], evidence_ids=[]),
        )
        interpretation = SimpleNamespace(status="COMPLETED", claims=claims)

        result = JudgeAgent(client).evaluate("question", EVIDENCE, interpretation, verification_result)

        self.assertEqual(client.chat.call_count, 2)
        self.assertEqual([claim.claim_id for claim in result.claims], ["a2-1", "a2-2"])
        self.assertEqual(result.status, "APPROVED")
        self.assertEqual(result.raw_response["adjudication_mode"], "CLAIM_LEVEL_BOUNDED")

    def test_incomplete_component_must_be_explicit_partial(self):
        client = Mock()
        payload = response()
        first_component = payload["rs_components"]["objective_endpoint"]
        first_component["assessment_status"] = "PARTIAL"
        first_component["value"] = None
        first_component["evidence_ids"] = []
        client.chat.return_value = SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(payload), raw={})
        result = self.evaluate(client)
        self.assertEqual(result.status, "APPROVED")
        self.assertEqual(result.rs_components[0].assessment_status, "PARTIAL")
        self.assertIsNone(result.rs_components[0].value)

    def test_fixed_named_component_schema_rejects_array_and_duplicate_ids(self):
        client = Mock()
        payload = response()
        payload["rs_components"] = [
            {"component_id": "compound_identity", "value": 4, "evidence_ids": ["ev-1"],
             "rationale": "one", "assessment_status": "ASSESSED"},
            {"component_id": "compound_identity", "value": 4, "evidence_ids": ["ev-1"],
             "rationale": "duplicate", "assessment_status": "ASSESSED"},
        ]
        client.chat.return_value = SimpleNamespace(model=JUDGE_MODEL, content=json.dumps(payload), raw={})
        result = self.evaluate(client)
        self.assertNotEqual(result.status, "APPROVED")
        self.assertTrue(any("RS components" in reason or "duplicate" in reason.lower() for reason in result.reasons))

    def test_python_ds_separates_partial_support_from_mixed_evidence(self):
        run_id = "score-run"
        source = make_source_record(
            provider="PubMed", source_url="https://example.test/study", title="Study",
            content="Experimental endpoint and outcome.", compound_name="drug", run_id=run_id,
        )
        package = EvidencePackage(
            original_hypothesis="drug endpoint", router_extraction={}, compounds={},
            run_id=run_id, direct_studies=[source],
        )
        claim_ids = ["c-supported", "c-partial", "c-mixed", "c-contradicted"]
        verification_result = SimpleNamespace(
            run_id=run_id, status="COMPLETED",
            claims=[SimpleNamespace(claim_id=claim_id, status="RECORDS_FOUND", records=[{"evidence_id": "a3"}], provider_errors={})
                    for claim_id in claim_ids],
        )
        handoff = Agent4Input(
            run_id=run_id, original_hypothesis="drug endpoint", evidence_package=package,
            agent2_summary={},
            agent2_claims=[{"claim_id": claim_id, "text": claim_id, "evidence_ids": [source.record_id]} for claim_id in claim_ids],
            agent3_findings=verification_result,
        )
        outcomes = ["SUPPORTED", "PARTIALLY_SUPPORTED", "MIXED_EVIDENCE", "CONTRADICTED"]
        judgments = [ClaimJudgment(
            claim_id=claim_id, decision="NEEDS_MORE_EVIDENCE", rationale="review", evidence_ids=[source.record_id],
            warnings=[], scientific_outcome=outcome,
        ) for claim_id, outcome in zip(claim_ids, outcomes)]
        components = [RSComponentAssessment(
            component_id=component_id, weight=weight,
            value=None if component_id == "objective_endpoint" else 4,
            evidence_ids=[] if component_id == "objective_endpoint" else [source.record_id],
            rationale="Incomplete dimension." if component_id == "objective_endpoint" else "Source-backed.",
            assessment_status="PARTIAL" if component_id == "objective_endpoint" else "ASSESSED",
        ) for component_id, weight in (
            ("objective_endpoint", 20), ("compound_identity", 20), ("modification_combination", 15),
            ("target_pathway", 10), ("model_species_conditions", 10), ("measured_outcome", 10),
            ("claim_finding_correspondence", 15),
        )]
        rs, ds, breakdown = JudgeAgent._calculate_rs_ds(handoff, judgments, components)
        self.assertEqual(ds, 50)
        self.assertEqual(breakdown["decision_score"]["counts"]["MIXED_EVIDENCE"], 1)
        self.assertEqual(breakdown["decision_score"]["denominator"], 3)
        self.assertEqual(breakdown["decision_score"]["mixed_evidence_claim_ids"], ["c-mixed"])
        self.assertEqual(breakdown["relevance_score"]["status"], "PARTIAL")
        self.assertEqual(breakdown["relevance_score"]["assessed_weight_coverage_pct"], 80)

    def test_agent4_contract_rejects_missing_agent3_claim_accounting(self):
        run_id = "contract-run"
        source = make_source_record(
            provider="PubMed", source_url="https://example.test/study", title="Study",
            content="Experimental endpoint and outcome.", compound_name="drug", run_id=run_id,
        )
        package = EvidencePackage(
            original_hypothesis="drug", router_extraction={}, compounds={}, run_id=run_id,
            direct_studies=[source],
        )
        with self.assertRaisesRegex(ValueError, "exactly match"):
            Agent4Input(
                run_id=run_id, original_hypothesis="drug", evidence_package=package,
                agent2_summary={}, agent2_claims=[{"claim_id": "c1", "evidence_ids": [source.record_id]}],
                agent3_findings=SimpleNamespace(run_id=run_id, claims=[]),
            )

    def test_invalid_judge_json_fails_closed_and_retries(self):
        client = Mock()
        client.chat.side_effect = [
            SimpleNamespace(model=JUDGE_MODEL, content="not json", raw={"attempt": 1}),
            SimpleNamespace(model=JUDGE_MODEL, content="not json", raw={"attempt": 2}),
        ]
        result = self.evaluate(client)
        self.assertEqual(client.chat.call_count, 2)
        self.assertEqual(result.status, "NEEDS_MORE_EVIDENCE")
        self.assertEqual(result.claims[0].decision, "NEEDS_MORE_EVIDENCE")
        self.assertEqual(result.raw_response, {"attempt": 2})

    def test_model_unavailable_returns_safe_abstention(self):
        client = Mock()
        client.chat.side_effect = OllamaUnavailable("service unavailable")
        result = self.evaluate(client)
        self.assertEqual(result.status, "NEEDS_MORE_EVIDENCE")
        self.assertIsNone(result.model)
        self.assertIn("unavailable", result.reasons[0])


if __name__ == "__main__":
    unittest.main()
