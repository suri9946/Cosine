"""Independent claim review with deterministic evidence and pathway safeguards."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping, Sequence

from agents.ollama_client import JUDGE_MODEL, OllamaClient, OllamaError
from agents.contracts import Agent4Input


class JudgeOutputInvalid(ValueError):
    """The Judge model response violates the review contract."""

    def __init__(self, message: str, *, raw_response: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.raw_response = raw_response


@dataclass(frozen=True)
class ClaimJudgment:
    claim_id: str
    decision: str
    rationale: str
    evidence_ids: list[str]
    warnings: list[str]
    claim_verdict: str = "INSUFFICIENT_EVIDENCE"
    evidence_validation_score: int = 0
    answer_relevance_score: int = 0
    ars_status: str = "SCORED"


@dataclass(frozen=True)
class JudgeResult:
    status: str
    claims: list[ClaimJudgment]
    answer: str
    reasons: list[str]
    model: str | None
    raw_response: dict[str, Any] | None
    evidence_validation_score: int = 0
    answer_relevance_score: int = 0
    ars_status: str = "SCORED"
    relevance_score: int | None = None
    decision_score: int | None = None
    score_breakdown: dict[str, Any] | None = None


_CLAIM_VERDICTS = (
    "SUPPORTED",
    "CONTRADICTED",
    "MIXED",
    "INSUFFICIENT_EVIDENCE",
    "NOT_EVALUABLE",
)


_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"claims": {"type": "array", "items": {
        "type": "object", "properties": {
            "claim_id": {"type": "string"},
            "decision": {"type": "string", "enum": ["APPROVED", "APPROVED_WITH_LIMITATIONS", "NEEDS_REVISION", "NEEDS_MORE_EVIDENCE", "ABSTAIN"]},
            "claim_verdict": {"type": "string", "enum": list(_CLAIM_VERDICTS)},
            "evidence_validation_score": {"type": "integer", "minimum": 0, "maximum": 100},
            "answer_relevance_score": {"type": "integer", "minimum": 0, "maximum": 100},
            "rationale": {"type": "string"},
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
        }, "required": ["claim_id", "decision", "claim_verdict", "evidence_validation_score", "answer_relevance_score", "rationale", "evidence_ids"]
    }}, "answer": {"type": "string"}}, "required": ["claims", "answer"]
}

_PATHWAY_ERROR = re.compile(r"\b(?:AMPA|APABA)\b", re.I)
_NAPQI = re.compile(r"\b(?:NAPQI|toxic metabolite|metabolism|metabolite)\b", re.I)


def _field(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


class JudgeAgent:
    """Judge Agent 2 claims against source evidence and Agent 3 candidates."""

    def __init__(self, client: OllamaClient | None = None, *, model: str = JUDGE_MODEL,
                 max_evidence: int = 8, max_abstract_chars: int = 1800, max_tokens: int = 900) -> None:
        self.client = client or OllamaClient()
        self.model = model
        self.max_evidence = max_evidence
        self.max_abstract_chars = max_abstract_chars
        self.max_tokens = max_tokens

    def evaluate(
        self,
        question: str | Agent4Input,
        evidence: Sequence[Mapping[str, Any]] = (),
        interpretation: Any = None,
        verification: Any = None,
        *,
        compound_name: str = "",
        requested_endpoints: Sequence[str] = (),
    ) -> JudgeResult:
        handoff: Agent4Input | None = question if isinstance(question, Agent4Input) else None
        package_context: dict[str, Any] | None = None

        def with_scores(result: JudgeResult) -> JudgeResult:
            if handoff is None:
                return result
            rs, ds, breakdown = self._calculate_rs_ds(handoff)
            return replace(result, relevance_score=rs, decision_score=ds, score_breakdown=breakdown)

        if handoff is not None:
            question = handoff.original_hypothesis
            package = handoff.evidence_package
            records: dict[str, dict[str, Any]] = {}
            for field_name in (
                "direct_studies", "individual_compound_studies", "related_studies",
                "kg_guided_studies", "supporting_findings", "contradicting_findings",
                "neutral_findings",
            ):
                for record in getattr(package, field_name, ()) or ():
                    record_dict = asdict(record)
                    record_dict["evidence_id"] = record_dict.get("record_id", "")
                    records[record_dict["evidence_id"]] = record_dict
            evidence = list(records.values())
            interpretation = {
                "status": "COMPLETED",
                "claims": list(handoff.agent2_claims),
                "structured_summary": dict(handoff.agent2_summary),
            }
            verification = handoff.agent3_findings
            cov = getattr(package, "coverage", None)
            package_context = {
                "run_id": package.run_id,
                "coverage": asdict(cov) if cov is not None else {},
                "direct_study_ids": [getattr(r, "record_id", "") for r in package.direct_studies],
                "related_study_ids": [getattr(r, "record_id", "") for r in package.related_studies],
                "graph_paths": package.graph_paths,
                "study_compounds": [asdict(item) for item in package.study_compounds],
            }
        try:
            result = self._evaluate_once(
                question, evidence, interpretation, verification,
                compound_name=compound_name, requested_endpoints=requested_endpoints,
                evidence_package_context=package_context,
            )
            return with_scores(result)
        except JudgeOutputInvalid as first_error:
            try:
                result = self._evaluate_once(
                    question, evidence, interpretation, verification,
                    compound_name=compound_name,
                    requested_endpoints=requested_endpoints,
                    repair_feedback=(
                        "Your previous response violated the identifier/schema contract. "
                        "Return exactly one decision, claim_verdict, evidence_validation_score (0-100), and answer_relevance_score (0-100) "
                        "for each supplied claim, preserving each exact claim_id. "
                        "Use only evidence IDs supplied in local_evidence. Do not create claims or numeric IDs. "
                        "If the evidence is inadequate, choose NEEDS_MORE_EVIDENCE."
                    ),
                    evidence_package_context=package_context,
                )
                return with_scores(result)
            except (JudgeOutputInvalid, OllamaError) as retry_error:
                return with_scores(self._safe_abstention(
                    interpretation, "Judge output remained invalid after one retry", retry_error
                ))
        except OllamaError as exc:
            return with_scores(self._safe_abstention(interpretation, "Judge model is unavailable", exc))

    def _safe_abstention(self, interpretation: Any, reason: str, error: Exception) -> JudgeResult:
        """Keep the workflow auditable when Judge inference or validation fails."""
        claims = _field(interpretation, "claims", []) or []
        safe_claims: list[ClaimJudgment] = []
        for claim in claims:
            claim_id = str(_field(claim, "claim_id", ""))
            refs = _field(claim, "evidence_ids", []) or []
            safe_claims.append(ClaimJudgment(
                claim_id=claim_id,
                decision="NEEDS_MORE_EVIDENCE",
                rationale="No valid Judge review was produced; the draft was not approved.",
                evidence_ids=[ref for ref in refs if isinstance(ref, str)],
                warnings=["Judge inference or output validation failed; this is a safe fallback, not an AI review."],
                claim_verdict="INSUFFICIENT_EVIDENCE",
                evidence_validation_score=0,
                answer_relevance_score=0,
            ))
        raw = getattr(error, "raw_response", None)
        return JudgeResult(
            "NEEDS_MORE_EVIDENCE", safe_claims, "",
            [f"{reason}; abstained safely ({type(error).__name__})."], None, raw, 0, 0,
        )

    @staticmethod
    def _calculate_rs_ds(handoff: Agent4Input) -> tuple[int | None, int | None, dict[str, Any]]:
        """Calculate run-scoped evidence relevance (RS) and decision support (DS).

        RS measures textual coverage of the hypothesis by Agent 1 study records.
        DS measures independent Agent 3 claim verification. Neither is a probability.
        """
        package = handoff.evidence_package
        records_by_id: dict[str, Any] = {}
        for field_name in (
            "direct_studies", "individual_compound_studies", "related_studies",
            "kg_guided_studies", "supporting_findings", "contradicting_findings",
            "neutral_findings",
        ):
            for record in getattr(package, field_name, ()) or ():
                records_by_id[str(getattr(record, "record_id", ""))] = record

        def tokens(text: str) -> set[str]:
            return {t for t in re.findall(r"[a-z0-9]{3,}", text.lower())
                    if t not in {"the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "has", "have", "does", "into", "between", "compared"}}

        hypothesis_terms = tokens(handoff.original_hypothesis)
        record_coverage: list[float] = []
        for record in records_by_id.values():
            text = f"{getattr(record, 'title', '')} {getattr(record, 'content', '')}"
            rec_terms = tokens(text)
            if hypothesis_terms and rec_terms:
                record_coverage.append(len(hypothesis_terms & rec_terms) / len(hypothesis_terms))
        rs = round(100 * sum(record_coverage) / len(record_coverage)) if record_coverage else None

        verification = handoff.agent3_findings
        verify_claims = _field(verification, "claims", []) or []
        statuses: list[float] = []
        for item in verify_claims:
            status = str(_field(item, "status", "")).upper()
            records = _field(item, "relevant_records", None)
            if records is None:
                records = _field(item, "records", []) or []
            if status not in {"RECORDS_FOUND", "COMPLETED"} or not records:
                continue
            supporting = _field(item, "supporting_records", []) or []
            contradicting = _field(item, "contradicting_records", []) or []
            if supporting and contradicting:
                statuses.append(0.5)
            elif supporting:
                statuses.append(1.0)
            elif contradicting:
                statuses.append(0.0)
            else:
                # Relevant literature with no classified stance is not evidence of support.
                statuses.append(0.5)
        ds = round(100 * sum(statuses) / len(statuses)) if statuses else None
        breakdown = {
            "method": "deterministic_run_scoped_v1",
            "relevance_score": {"value": rs, "evidence_records": len(record_coverage), "hypothesis_terms": len(hypothesis_terms)},
            "decision_score": {"value": ds, "assessable_claims": len(statuses), "claim_values": statuses},
            "interpretation": "Operational evidence coverage and verification indicators; not probabilities of truth.",
        }
        return rs, ds, breakdown

    def _evaluate_once(
        self,
        question: str,
        evidence: Sequence[Mapping[str, Any]],
        interpretation: Any,
        verification: Any,
        repair_feedback: str | None = None,
        compound_name: str = "",
        requested_endpoints: Sequence[str] = (),
        evidence_package_context: Mapping[str, Any] | None = None,
    ) -> JudgeResult:
        claims = _field(interpretation, "claims", []) or []
        stage_status = _field(interpretation, "status", "COMPLETED")
        verify_status = _field(verification, "status", "UNAVAILABLE")
        if not evidence or not claims or stage_status != "COMPLETED":
            return JudgeResult("ABSTAIN", [], "", ["Required local evidence or valid Agent 2 claims are unavailable."], None, None)
        selected = [dict(item) for item in evidence[:self.max_evidence]]
        allowed_ids = {str(item.get("evidence_id")) for item in selected if item.get("evidence_id")}
        claim_payload: list[dict[str, Any]] = []
        for claim in claims:
            claim_data = dict(claim) if isinstance(claim, Mapping) else vars(claim)
            refs = claim_data.get("evidence_ids", [])
            if not isinstance(refs, list) or any(ref not in allowed_ids for ref in refs):
                return JudgeResult("NEEDS_REVISION", [], "", ["Agent 2 claim references evidence outside the supplied Agent 1 result."], None, None)
            if claim_data.get("claim_type") != "unknown" and not refs:
                return JudgeResult("NEEDS_MORE_EVIDENCE", [], "", ["Factual claim has no local evidence reference."], None, None)
            claim_payload.append({key: claim_data.get(key) for key in
                                  ("claim_id", "text", "claim_type", "explanation", "evidence_ids", "uncertainty", "requires_verification")})

        verification_claims = _field(verification, "claims", []) or []
        external: list[dict[str, Any]] = []
        provider_errors = False
        expected_claim_ids = {str(_field(claim, "claim_id", "")) for claim in claims}
        returned_claim_ids = {str(_field(item, "claim_id", "")) for item in verification_claims}
        verification_gap = expected_claim_ids != returned_claim_ids
        for item in verification_claims:
            provider_errors = provider_errors or bool(_field(item, "provider_errors", {}))
            verification_gap = verification_gap or _field(item, "status", "UNAVAILABLE") != "RECORDS_FOUND"
            for record in (_field(item, "records", []) or []):
                data = dict(record) if isinstance(record, Mapping) else asdict(record)
                data["abstract"] = str(data.get("abstract", ""))[:self.max_abstract_chars]
                external.append(data)
        local_context = [{key: item.get(key) for key in (
            "evidence_id", "source_id", "source_title", "source_url", "page", "section", "text"
        )} for item in selected]
        for item in local_context:
            item["text"] = str(item.get("text", ""))[:2200]
        endpoint_text = ", ".join(requested_endpoints) if requested_endpoints else "the specific endpoint stated in the user's question"
        system = (
            "You are an independent scientific evidence judge. Evaluate each claim against the actual supplied "
            "passages, external literature records, and the user's exact hypothesis/requested endpoint "
            f"({endpoint_text}). Do not evaluate against generic medication safety unless asked. "
            "A search result is not proof; abstracts and source type matter. "
            "Do not infer scientific facts from model memory. Reject unsupported or off-topic statements, distinguish evidence from "
            "interpretation, preserve uncertainty, and abstain when needed. Cite only the provided local evidence IDs. "
            "Do not provide medical advice or dosing. Return only the requested JSON. "
            "Return exactly one review item for every supplied Agent 2 claim, with its exact claim_id, "
            "claim_verdict (SUPPORTED, CONTRADICTED, MIXED, INSUFFICIENT_EVIDENCE, or NOT_EVALUABLE), "
            "evidence_validation_score (integer 0-100 measuring literature corroboration), and "
            "answer_relevance_score (integer 0-100 measuring how directly the evidence addresses the user's question). "
            "Never pair NOT_EVALUABLE with APPROVED, and never pair INSUFFICIENT_EVIDENCE with APPROVED or SUPPORTED. "
            "Scores are operational quality indicators, not truth probabilities. "
            "Evidence IDs must be copied exactly from the supplied local evidence; never invent or renumber them. "
            "Do not create extra claims. If evidence is insufficient, use NEEDS_MORE_EVIDENCE."
        )
        if repair_feedback:
            system += " " + repair_feedback
        user = json.dumps({
            "question": question,
            "requested_endpoint": endpoint_text,
            "allowed_claim_ids": [str(_field(claim, "claim_id", "")) for claim in claims],
            "allowed_evidence_ids": sorted(allowed_ids),
            "local_evidence": local_context,
            "agent2_claims": claim_payload,
            "agent3_literature_candidates": external,
            "agent1_evidence_package": dict(evidence_package_context or {}),
        }, ensure_ascii=False)
        output_schema = deepcopy(_SCHEMA)
        output_schema["properties"]["claims"]["minItems"] = len(claim_payload)
        output_schema["properties"]["claims"]["maxItems"] = len(claim_payload)
        output_schema["properties"]["claims"]["items"]["properties"]["claim_id"]["enum"] = [
            str(claim["claim_id"]) for claim in claim_payload]
        output_schema["properties"]["claims"]["items"]["properties"]["evidence_ids"]["items"]["enum"] = sorted(allowed_ids)
        response = self.client.chat(self.model, [{"role": "system", "content": system},
            {"role": "user", "content": user}], temperature=0.0, max_tokens=self.max_tokens, format=output_schema)
        if response.raw.get("done") is False:
            raise JudgeOutputInvalid("Judge output was truncated before completion.", raw_response=response.raw)
        try:
            parsed = json.loads(response.content)
        except json.JSONDecodeError as exc:
            raise JudgeOutputInvalid("Judge returned invalid JSON.", raw_response=response.raw) from exc
        items = parsed.get("claims") if isinstance(parsed, dict) else None
        answer = parsed.get("answer") if isinstance(parsed, dict) else None
        if not isinstance(items, list) or not isinstance(answer, str):
            raise JudgeOutputInvalid("Judge response is missing claims or answer.", raw_response=response.raw)
        by_id = {str(_field(c, "claim_id", "")): c for c in claims}
        records_by_claim = {
            str(_field(vc, "claim_id", "")): (_field(vc, "records", []) or [])
            for vc in verification_claims
        }
        judgments: list[ClaimJudgment] = []
        invalid_refs = False
        is_paracetamol_scope = (
            any(tok in f"{question} {compound_name}".lower() for tok in ("paracetamol", "acetaminophen", "apap"))
        )
        for item in items:
            if not isinstance(item, dict) or item.get("claim_id") not in by_id:
                raise JudgeOutputInvalid("Judge returned an unknown claim ID.", raw_response=response.raw)
            decision, rationale, refs = item.get("decision"), item.get("rationale"), item.get("evidence_ids")
            if (not isinstance(decision, str) or decision not in {"APPROVED", "APPROVED_WITH_LIMITATIONS", "NEEDS_REVISION", "NEEDS_MORE_EVIDENCE", "ABSTAIN"}
                    or not isinstance(rationale, str) or not isinstance(refs, list)
                    or any(not isinstance(ref, str) for ref in refs)):
                raise JudgeOutputInvalid("Judge returned invalid decision fields.", raw_response=response.raw)
            raw_verdict = item.get("claim_verdict")
            claim_verdict = raw_verdict if isinstance(raw_verdict, str) and raw_verdict in _CLAIM_VERDICTS else (
                "SUPPORTED" if decision == "APPROVED" else
                "MIXED" if decision == "APPROVED_WITH_LIMITATIONS" else
                "CONTRADICTED" if decision == "NEEDS_REVISION" else
                "INSUFFICIENT_EVIDENCE"
            )
            raw_evs = item.get("evidence_validation_score")
            raw_ars = item.get("answer_relevance_score")
            evs = max(0, min(100, int(round(raw_evs)))) if isinstance(raw_evs, (int, float)) else (
                80 if decision == "APPROVED" else 65 if decision == "APPROVED_WITH_LIMITATIONS" else 20
            )
            ars = max(0, min(100, int(round(raw_ars)))) if isinstance(raw_ars, (int, float)) else (
                80 if decision in {"APPROVED", "APPROVED_WITH_LIMITATIONS"} else 40
            )
            source_claim = by_id[item["claim_id"]]
            # Agent 4 may independently select any supplied Agent 1 record,
            # but cannot cite an ID absent from the retrieval input.
            invalid_refs = invalid_refs or any(ref not in allowed_ids for ref in refs)
            if _field(source_claim, "claim_type", "") != "unknown" and not refs:
                invalid_refs = True
            text = str(_field(source_claim, "text", ""))
            pathway_flag = bool((is_paracetamol_scope or _NAPQI.search(text)) and _PATHWAY_ERROR.search(text) and _NAPQI.search(text))
            warnings = ["Potential AMPA/APABA toxic-metabolite pathway claim requires direct authoritative evidence."] if pathway_flag else []
            if pathway_flag:
                decision = "NEEDS_REVISION"
                claim_verdict = "CONTRADICTED"
                evs = min(evs, 40)
            elif _field(source_claim, "claim_type", "") == "unknown":
                decision = "NEEDS_MORE_EVIDENCE"
                claim_verdict = "INSUFFICIENT_EVIDENCE"
                evs = min(evs, 30)
            if claim_verdict in {"CONTRADICTED", "MIXED"} and evs > 40:
                evs = 40
                if claim_verdict == "CONTRADICTED":
                    decision = "NEEDS_REVISION"
            if not records_by_claim.get(item["claim_id"]) and verify_status != "COMPLETED":
                if claim_verdict == "SUPPORTED":
                    claim_verdict = "INSUFFICIENT_EVIDENCE"
                evs = min(evs, 35)
                ars_status = "MISSING_RETRIEVAL" if ars == 0 else "SCORED"
            elif claim_verdict in {"CONTRADICTED", "MIXED"}:
                ars_status = "CONTRADICTORY"
            else:
                ars_status = "LOW_RELEVANCE" if ars < 30 else "SCORED"

            # Deterministic verdict consistency enforcement:
            # 1. NOT_EVALUABLE can NEVER pair with APPROVED / APPROVED_WITH_LIMITATIONS
            # 2. INSUFFICIENT_EVIDENCE can NEVER pair with APPROVED / SUPPORTED
            # 3. Missing evidence_ids for non-unknown claims -> NEEDS_REVISION / NOT_EVALUABLE
            if not refs and _field(source_claim, "claim_type", "") != "unknown":
                claim_verdict = "NOT_EVALUABLE"
                decision = "NEEDS_REVISION"
                evs = 0
                ars_status = "LOW_RELEVANCE"
            if claim_verdict == "NOT_EVALUABLE" and decision in {"APPROVED", "APPROVED_WITH_LIMITATIONS"}:
                decision = "NEEDS_REVISION"
                evs = min(evs, 20)
            if claim_verdict == "INSUFFICIENT_EVIDENCE" and decision in {"APPROVED", "APPROVED_WITH_LIMITATIONS"}:
                decision = "NEEDS_MORE_EVIDENCE"
                evs = min(evs, 35)

            judgments.append(ClaimJudgment(
                item["claim_id"], decision, rationale, refs, warnings,
                claim_verdict, evs, ars, ars_status,
            ))
        if invalid_refs:
            return JudgeResult("NEEDS_REVISION", judgments, "", ["Judge cited an unknown or missing local evidence ID."], response.model, response.raw, 0, 0, "LOW_RELEVANCE")
        if len(judgments) != len(claims):
            raise JudgeOutputInvalid("Judge did not return a decision for every claim.", raw_response=response.raw)
        overall_evs = round(sum(j.evidence_validation_score for j in judgments) / len(judgments)) if judgments else 0
        overall_ars = round(sum(j.answer_relevance_score for j in judgments) / len(judgments)) if judgments else 0
        decisions = {j.decision for j in judgments}
        if any(j.warnings for j in judgments):
            status = "NEEDS_REVISION"
        elif "NEEDS_REVISION" in decisions:
            status = "NEEDS_REVISION"
        elif "ABSTAIN" in decisions:
            status = "ABSTAIN"
        elif ("NEEDS_MORE_EVIDENCE" in decisions or verify_status != "COMPLETED"
              or provider_errors or verification_gap):
            status = "NEEDS_MORE_EVIDENCE"
        elif "APPROVED_WITH_LIMITATIONS" in decisions:
            status = "APPROVED_WITH_LIMITATIONS"
        else:
            status = "APPROVED"
        # Expose only claim text which survived review; discard free-form summary.
        approved_text = [str(_field(by_id[j.claim_id], "text", "")) for j in judgments
                         if j.decision in {"APPROVED", "APPROVED_WITH_LIMITATIONS"}]
        reasons = ["Agent 4 decisions are rule-checked draft assessments, not proof of scientific accuracy."]
        if verify_status != "COMPLETED" or provider_errors or verification_gap:
            reasons.append("Independent literature verification was partial or unavailable.")
        return JudgeResult(
            status, judgments, "\n".join(approved_text), reasons,
            response.model, response.raw, overall_evs, overall_ars,
        )
