"""Validated, run-scoped handoff contracts for COSIN agents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from agents.retrieval.source_record import EvidencePackage


def _package_evidence_ids(package: EvidencePackage) -> set[str]:
    ids: set[str] = set()
    for field_name in (
        "direct_studies", "individual_compound_studies", "related_studies",
        "kg_guided_studies", "supporting_findings", "contradicting_findings",
        "neutral_findings",
    ):
        for record in getattr(package, field_name, ()) or ():
            record_id = getattr(record, "record_id", "")
            if record_id:
                ids.add(str(record_id))
    return ids


def _validate_current_run_provenance(package: EvidencePackage, run_id: str) -> None:
    evidence_ids = _package_evidence_ids(package)
    for field_name in (
        "direct_studies", "individual_compound_studies", "related_studies",
        "kg_guided_studies", "supporting_findings", "contradicting_findings",
        "neutral_findings",
    ):
        for record in getattr(package, field_name, ()) or ():
            record_id = str(getattr(record, "record_id", "") or "")
            if not record_id:
                raise ValueError(f"EvidencePackage {field_name} contains a source without a stable evidence ID")
            if getattr(record, "run_id", "") != run_id:
                raise ValueError(f"Evidence record {record_id} does not belong to the current run")
    for edge in getattr(package, "graph_edges", ()) or ():
        if getattr(edge, "run_id", "") != run_id or not getattr(edge, "source_id", ""):
            raise ValueError("Knowledge graph edge lacks current-run provenance or a source ID")
    for link in getattr(package, "study_compounds", ()) or ():
        if getattr(link, "run_id", "") != run_id:
            raise ValueError("Study-compound mapping belongs to a different research run")
        if getattr(link, "evidence_id", "") not in evidence_ids:
            raise ValueError("Study-compound mapping references evidence outside this package")
    for context in getattr(package, "toxicity_contexts", ()) or ():
        if getattr(context, "run_id", "") != run_id:
            raise ValueError("Toxicity context belongs to a different research run")
    for bundle in (getattr(package, "compounds", {}) or {}).values():
        if bundle and bundle.get("run_id") != run_id:
            raise ValueError("Compound identity data lacks current-run provenance")


def _claims_as_dicts(claims: Sequence[Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for claim in claims:
        if isinstance(claim, Mapping):
            item = dict(claim)
        elif hasattr(claim, "__dict__"):
            item = {k: v for k, v in vars(claim).items() if not k.startswith("_")}
        else:
            raise TypeError("Agent claims must be mappings or dataclass-like objects")
        result.append(item)
    return result


@dataclass(frozen=True)
class Agent3Input:
    """Independent Agent 3 search inputs tied to one current run.

    Agent 3 can run the hypothesis and counter-evidence paths without an Agent 2
    result; claim verification is populated when Agent 2 claims are available.
    """

    run_id: str
    original_hypothesis: str
    evidence_package: EvidencePackage
    agent2_summary: Mapping[str, Any] | None = None
    agent2_claims: Sequence[Mapping[str, Any]] = ()
    agent2_failure: str | None = None

    def __post_init__(self) -> None:
        if not self.run_id or self.evidence_package.run_id != self.run_id:
            raise ValueError("Agent 3 handoff run_id does not match the EvidencePackage")
        _validate_current_run_provenance(self.evidence_package, self.run_id)
        if not self.original_hypothesis.strip():
            raise ValueError("Agent 3 handoff requires the original hypothesis")
        allowed_ids = _package_evidence_ids(self.evidence_package)
        if self.agent2_summary is not None and not isinstance(self.agent2_summary, Mapping):
            raise TypeError("Agent 3 requires Agent 2's structured scientific summary")
        claim_ids: set[str] = set()
        for claim in _claims_as_dicts(self.agent2_claims):
            claim_id = str(claim.get("claim_id") or "")
            if not claim_id or claim_id in claim_ids:
                raise ValueError("Agent 3 handoff requires unique, non-empty claim IDs")
            claim_ids.add(claim_id)
            refs = claim.get("evidence_ids", ()) or ()
            if not isinstance(refs, (list, tuple)):
                raise TypeError(f"Agent 2 claim {claim_id} evidence_ids must be a list")
            if any(str(ref) not in allowed_ids for ref in refs):
                raise ValueError(f"Agent 2 claim {claim_id} cites evidence outside the current run")


@dataclass(frozen=True)
class Agent4Input:
    """The four required scientific assessment inputs, scoped to one run."""

    run_id: str
    original_hypothesis: str
    evidence_package: EvidencePackage
    agent2_summary: Mapping[str, Any]
    agent2_claims: Sequence[Mapping[str, Any]]
    agent3_findings: Any
    evidence_registry: Sequence[Any] = ()

    def __post_init__(self) -> None:
        if not self.run_id or self.evidence_package.run_id != self.run_id:
            raise ValueError("Agent 4 handoff run_id does not match the EvidencePackage")
        _validate_current_run_provenance(self.evidence_package, self.run_id)
        if not self.original_hypothesis.strip():
            raise ValueError("Agent 4 handoff requires the original hypothesis")
        if not isinstance(self.agent2_summary, Mapping):
            raise TypeError("Agent 4 requires Agent 2's structured scientific summary")
        allowed_ids = _package_evidence_ids(self.evidence_package)
        claim_ids: set[str] = set()
        for claim in _claims_as_dicts(self.agent2_claims):
            claim_id = str(claim.get("claim_id") or "")
            if not claim_id or claim_id in claim_ids:
                raise ValueError("Agent 4 requires unique, non-empty Agent 2 claim IDs")
            claim_ids.add(claim_id)
            refs = claim.get("evidence_ids", ()) or ()
            if not isinstance(refs, (list, tuple)):
                raise TypeError("Agent 2 claim evidence_ids must be a list")
            if any(str(ref) not in allowed_ids for ref in refs):
                raise ValueError("Agent 4 received an Agent 2 claim outside the current run")
        verification_run_id = getattr(self.agent3_findings, "run_id", "")
        if isinstance(self.agent3_findings, Mapping):
            verification_run_id = self.agent3_findings.get("run_id", verification_run_id)
        if verification_run_id and verification_run_id != self.run_id:
            raise ValueError("Agent 3 findings belong to a different research run")

        registry_ids: set[str] = set()
        for record in self.evidence_registry:
            record_id = str(
                record.get("evidence_id", "") if isinstance(record, Mapping)
                else getattr(record, "evidence_id", "")
            )
            record_run_id = str(
                record.get("run_id", "") if isinstance(record, Mapping)
                else getattr(record, "run_id", "")
            )
            if not record_id or record_id in registry_ids:
                raise ValueError("Agent 4 evidence registry requires unique, non-empty evidence IDs")
            if record_run_id != self.run_id:
                raise ValueError(f"Agent 4 evidence record {record_id} does not belong to the current run")
            registry_ids.add(record_id)

        verification_claims = _field(self.agent3_findings, "claims", []) or []
        returned_ids = [str(_field(item, "claim_id", "") or "") for item in verification_claims]
        if len(returned_ids) != len(set(returned_ids)):
            raise ValueError("Agent 3 returned duplicate claim verification IDs")
        if set(returned_ids) != claim_ids:
            raise ValueError("Agent 3 claim verification IDs do not exactly match Agent 2 claim IDs")

        # Validate run provenance on all Agent 3 candidate records when supplied.
        paths = []
        for name in ("original_hypothesis_search", "claim_searches", "counter_evidence_searches"):
            value = _field(self.agent3_findings, name, None)
            if isinstance(value, (list, tuple)):
                paths.extend(value)
            elif value is not None:
                paths.append(value)
        paths.extend(verification_claims)
        for path in paths:
            path_run_id = _field(path, "run_id", "")
            if path_run_id and path_run_id != self.run_id:
                raise ValueError("Agent 3 search path belongs to a different research run")
            for record in _field(path, "records", []) or []:
                record_run_id = _field(record, "run_id", "")
                if record_run_id and record_run_id != self.run_id:
                    raise ValueError("Agent 3 publication belongs to a different research run")


def _field(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)
