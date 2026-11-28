"""Ordered multi-agent orchestration with Workflow A (Assistant) & Workflow B (Investigation)."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents.agent0_router import WORKFLOW_A, route_query
from agents.chemistry_pharmacology_agent import ChemistryPharmacologyAgent
from agents.judge_agent import JudgeAgent
from agents.knowledge_agent import KnowledgeAgent
from agents.literature_verification_agent import LiteratureVerificationAgent


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _plain(value: Any) -> Any:
    if is_dataclass(value):
        return {item.name: _plain(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if hasattr(value, "__dict__"):
        return {str(key): _plain(item) for key, item in vars(value).items()
                if not str(key).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


@dataclass(frozen=True)
class ResearchRun:
    request_id: str
    question: str
    status: str
    answer: str
    retrieval_assessment: dict[str, Any]
    evidence: list[dict[str, Any]]
    interpretation: Any
    verification: Any
    judgment: Any
    stage_errors: dict[str, str]
    audit_path: str | None
    stage_timings_ms: dict[str, int] = field(default_factory=dict)
    workflow: str = "B"
    compound_name: str = ""
    compound_cid: int | None = None
    compound_smiles: str | None = None
    compound_formula: str | None = None
    compound_mw: float | None = None
    structure_png_b64: str | None = None
    source_records: list[dict[str, Any]] = field(default_factory=list)
    source_status: dict[str, str] = field(default_factory=dict)
    evidence_validation_score: int | None = None
    answer_relevance_score: int | None = None
    claim_verdicts: list[dict[str, Any]] = field(default_factory=list)
    router_result: dict[str, Any] | None = None
    intent_type: str | None = None


def _format_workflow_a_answer(compound_name: str, compound_data: dict[str, Any], dailymed_data: dict[str, Any]) -> str:
    """Format a concise, source-grounded Research Assistant summary without Ollama."""
    lines: list[str] = []
    if compound_data.get("found"):
        lines.append(
            f"**{compound_name.title()}** (PubChem CID {compound_data.get('cid')}): "
            f"Formula `{compound_data.get('molecular_formula') or 'N/A'}`, "
            f"Molecular Weight `{compound_data.get('molecular_weight') or 'N/A'} g/mol`, "
            f"SMILES `{compound_data.get('canonical_smiles') or 'N/A'}`."
        )
        if compound_data.get("iupac_name"):
            lines.append(f"IUPAC Name: {compound_data['iupac_name']}.")
        pharm = compound_data.get("pharmacology_notes") or []
        if pharm:
            lines.append("Pharmacology Summary: " + " ".join(pharm[:2]))
    else:
        lines.append(f"No PubChem compound record was found for '{compound_name or 'the requested query'}'.")

    dm_status = dailymed_data.get("label_status", "UNAVAILABLE")
    if dm_status == "AVAILABLE":
        sections = dailymed_data.get("sections") or {}
        lines.append(f"DailyMed Product Label (setid: {dailymed_data.get('setid')}): {dailymed_data.get('title')}.")
        if sections.get("INDICATIONS AND USAGE"):
            lines.append(f"Indications: {sections['INDICATIONS AND USAGE'][:400]}")
        if sections.get("WARNINGS"):
            lines.append(f"Warnings: {sections['WARNINGS'][:400]}")
    else:
        lines.append(f"DailyMed Product Label: {dm_status} — {dailymed_data.get('message', 'No FDA SPL label found.')}")
    return "\n\n".join(lines)


class ResearchOrchestrator:
    def __init__(self, retriever: KnowledgeAgent | None = None,
                 interpreter: ChemistryPharmacologyAgent | None = None,
                 verifier: LiteratureVerificationAgent | None = None,
                 judge: JudgeAgent | None = None,
                 *, audit_dir: Path | str | None = None, top_k: int = 8) -> None:
        self.retriever = retriever or KnowledgeAgent(top_k=top_k)
        self.interpreter = interpreter or ChemistryPharmacologyAgent()
        self.verifier = verifier or LiteratureVerificationAgent()
        self.judge = judge or JudgeAgent()
        self.audit_dir = Path(audit_dir) if audit_dir else PROJECT_ROOT / "data" / "processed" / "runs"
        self.top_k = top_k

    def run(self, question: str, on_progress: Any = None) -> ResearchRun:
        request_id = uuid.uuid4().hex
        run_started = time.perf_counter()
        timings: dict[str, int] = {}

        def finish(run: ResearchRun) -> ResearchRun:
            timings["total"] = round((time.perf_counter() - run_started) * 1000)
            return self._audit(replace(run, stage_timings_ms=dict(timings)))

        def notify(stage: str, status: str, details: Any = None) -> None:
            if callable(on_progress):
                try:
                    on_progress(stage, status, details)
                except Exception:
                    pass

        if not isinstance(question, str) or not question.strip():
            notify("intake", "failed", {"error": "question is empty"})
            return finish(ResearchRun(
                request_id, str(question or ""), "ABSTAIN", "", {"status": "INVALID_QUESTION"},
                [], None, None, None, {"intake": "question is empty"}, None,
            ))

        # Stage 0 — Rule-based Intent Detection & Routing (no Ollama)
        s0_start = time.perf_counter()
        notify("agent0", "running", {"stage_name": "Intent Detection & Routing"})
        router_res = route_query(question)
        timings["agent0"] = round((time.perf_counter() - s0_start) * 1000)
        router_dict = asdict(router_res)
        notify("agent0", "completed", {
            "router_result": router_dict,
            "workflow": router_res.workflow,
            "compound_name": router_res.compound_name,
            "intent_type": router_res.intent_type,
            "is_ambiguous": router_res.is_ambiguous,
            "timing_ms": timings["agent0"],
        })

        errors: dict[str, str] = {}
        stage_started = time.perf_counter()
        notify("agent1", "running", {"stage_name": "Multi-Source Scientific Retrieval"})

        compound_data: dict[str, Any] = {}
        dailymed_data: dict[str, Any] = {}
        source_records_plain: list[dict[str, Any]] = []
        source_status: dict[str, str] = {}

        try:
            if isinstance(self.retriever, KnowledgeAgent):
                retrieval_res = self.retriever.retrieve(
                    question,
                    compound_name=router_res.compound_name,
                    intent_type=router_res.intent_type,
                    workflow=router_res.workflow,
                    top_k=self.top_k,
                )
                compound_data = dict(retrieval_res.compound_data or {})
                dailymed_data = dict(retrieval_res.dailymed_data or {})
                source_status = dict(retrieval_res.source_status or {})
                source_records_plain = [_plain(r) for r in retrieval_res.source_records]
                evidence = [
                    {
                        "evidence_id": rec.record_id,
                        "chunk_id": rec.record_id,
                        "rank": idx,
                        "source": rec.title or rec.provider,
                        "source_title": rec.title or rec.provider,
                        "source_id": rec.record_id,
                        "provider": rec.provider,
                        "source_url": rec.source_url,
                        "section": rec.metadata.get("section", rec.provider.upper()),
                        "page": None,
                        "text": rec.content,
                        "content": rec.content,
                        "compound_name": rec.compound_name,
                        "pmid": rec.pmid,
                        "pmc_id": rec.pmc_id,
                        "pubchem_cid": rec.pubchem_cid,
                        "spl_setid": rec.spl_setid,
                        "retrieved_at": rec.retrieved_at,
                        "content_hash": rec.content_hash,
                        "relevance_score": rec.relevance_score,
                    }
                    for idx, rec in enumerate(retrieval_res.source_records, start=1)
                ]
                assessment = self.retriever.assess_evidence(question, evidence)
            else:
                evidence = self.retriever.search(question, top_k=self.top_k)
                assessment = self.retriever.assess_evidence(question, evidence)
        except Exception as exc:
            timings["agent1"] = round((time.perf_counter() - stage_started) * 1000)
            notify("agent1", "failed", {"error": type(exc).__name__})
            return finish(ResearchRun(
                request_id, question, "ABSTAIN", "", {"status": "RETRIEVAL_FAILED"}, [],
                exc, None, None, {"agent1": type(exc).__name__}, None,
                workflow=router_res.workflow,
                compound_name=router_res.compound_name,
                router_result=router_dict,
                intent_type=router_res.intent_type,
            ))

        timings["agent1"] = round((time.perf_counter() - stage_started) * 1000)
        a1_status = "completed" if assessment.get("status") == "RETRIEVAL_RELEVANT_REVIEW_REQUIRED" else "needs_attention"
        notify("agent1", a1_status, {
            "evidence": evidence,
            "assessment": assessment,
            "candidates_count": len(evidence),
            "source_status": source_status,
            "timing_ms": timings["agent1"],
        })

        common_kwargs: dict[str, Any] = {
            "workflow": router_res.workflow,
            "compound_name": router_res.compound_name or str(compound_data.get("compound_name", "")),
            "compound_cid": compound_data.get("cid"),
            "compound_smiles": compound_data.get("canonical_smiles"),
            "compound_formula": compound_data.get("molecular_formula"),
            "compound_mw": compound_data.get("molecular_weight"),
            "structure_png_b64": compound_data.get("structure_png_b64"),
            "source_records": source_records_plain,
            "source_status": source_status,
            "router_result": router_dict,
            "intent_type": router_res.intent_type,
        }

        # Workflow A — Fast Research Assistant Path (No Ollama, skips Agents 2-4)
        if router_res.workflow == WORKFLOW_A:
            notify("agent2", "skipped", {"message": "Bypassed in Workflow A (Research Assistant)"})
            notify("agent3", "skipped", {"message": "Bypassed in Workflow A (Research Assistant)"})
            notify("agent4", "skipped", {"message": "Bypassed in Workflow A (Research Assistant)"})
            answer_a = _format_workflow_a_answer(
                common_kwargs["compound_name"], compound_data, dailymed_data
            )
            status_a = "COMPLETED" if (compound_data.get("found") or evidence) else "NEEDS_MORE_EVIDENCE"
            return finish(ResearchRun(
                request_id, question, status_a, answer_a, assessment, evidence,
                None, None, None, errors, None, **common_kwargs,
            ))

        # Workflow B — Full Research Investigation
        if assessment.get("status") != "RETRIEVAL_RELEVANT_REVIEW_REQUIRED":
            notify("agent2", "waiting", {"message": "Skipped due to insufficient retrieval evidence"})
            notify("agent3", "waiting", {"message": "Skipped due to insufficient retrieval evidence"})
            notify("agent4", "waiting", {"message": "Skipped due to insufficient retrieval evidence"})
            return finish(ResearchRun(
                request_id, question, "ABSTAIN", "", assessment, evidence, None, None, None,
                {}, None, **common_kwargs,
            ))

        stage_started = time.perf_counter()
        notify("agent2", "running", {
            "stage_name": "Chemistry & Pharmacology Analysis",
            "model": getattr(self.interpreter, "model", "ChemLLM-7B"),
        })
        try:
            interpretation = self.interpreter.interpret(
                question,
                evidence,
                compound_name=common_kwargs["compound_name"],
                compound_smiles=common_kwargs["compound_smiles"],
            )
        except TypeError:
            # Backward compatibility for mock interpreters in tests
            interpretation = self.interpreter.interpret(question, evidence)
        except Exception as exc:
            timings["agent2"] = round((time.perf_counter() - stage_started) * 1000)
            notify("agent2", "failed", {"error": type(exc).__name__})
            return finish(ResearchRun(
                request_id, question, "PARTIAL", "", assessment, evidence, exc, None, None,
                {"agent2": type(exc).__name__}, None, **common_kwargs,
            ))
        timings["agent2"] = round((time.perf_counter() - stage_started) * 1000)
        a2_status = "completed" if getattr(interpretation, "status", "") == "COMPLETED" else "needs_attention"
        notify("agent2", a2_status, {
            "interpretation": interpretation,
            "claims": getattr(interpretation, "claims", []),
            "timing_ms": timings["agent2"],
        })
        if getattr(interpretation, "status", "") != "COMPLETED":
            notify("agent3", "waiting", {"message": "Skipped due to incomplete interpretation"})
            notify("agent4", "waiting", {"message": "Skipped due to incomplete interpretation"})
            return finish(ResearchRun(
                request_id, question, "ABSTAIN", "", assessment, evidence,
                interpretation, None, None, {}, None, **common_kwargs,
            ))

        stage_started = time.perf_counter()
        notify("agent3", "running", {
            "stage_name": "Scientific Literature Verification",
            "providers": ["NCBI PubMed", "Europe PMC"],
        })
        try:
            synonyms = list(compound_data.get("synonyms") or [])
            try:
                verification = self.verifier.verify(
                    interpretation.claims,
                    compound_name=common_kwargs["compound_name"],
                    compound_aliases=synonyms,
                )
            except TypeError:
                verification = self.verifier.verify(interpretation.claims)
        except Exception as exc:
            errors["agent3"] = type(exc).__name__
            verification = {"status": "UNAVAILABLE", "claims": [], "warnings": ["Verifier raised an error."]}
        timings["agent3"] = round((time.perf_counter() - stage_started) * 1000)
        v_status = verification.get("status", "") if isinstance(verification, dict) else getattr(verification, "status", "")
        a3_status = "completed" if v_status == "COMPLETED" else ("failed" if v_status == "UNAVAILABLE" else "needs_attention")
        notify("agent3", a3_status, {
            "verification": verification,
            "status": v_status,
            "timing_ms": timings["agent3"],
        })

        stage_started = time.perf_counter()
        notify("agent4", "running", {
            "stage_name": "Scientific Quality Review",
            "model": getattr(self.judge, "model", "llama3.2:3b"),
        })
        try:
            try:
                judgment = self.judge.evaluate(
                    question, evidence, interpretation, verification,
                    compound_name=common_kwargs["compound_name"],
                )
            except TypeError:
                judgment = self.judge.evaluate(question, evidence, interpretation, verification)
        except Exception as exc:
            errors["agent4"] = type(exc).__name__
            timings["agent4"] = round((time.perf_counter() - stage_started) * 1000)
            notify("agent4", "failed", {"error": type(exc).__name__})
            return finish(ResearchRun(
                request_id, question, "ABSTAIN", "", assessment, evidence,
                interpretation, verification, exc, errors, None, **common_kwargs,
            ))
        timings["agent4"] = round((time.perf_counter() - stage_started) * 1000)
        final_status = judgment.status
        if errors or final_status not in {"APPROVED", "APPROVED_WITH_LIMITATIONS"}:
            if final_status in {"APPROVED", "APPROVED_WITH_LIMITATIONS"}:
                final_status = "NEEDS_MORE_EVIDENCE"

        claim_verdicts = [
            {
                "claim_id": c.claim_id,
                "decision": c.decision,
                "claim_verdict": getattr(c, "claim_verdict", "INSUFFICIENT_EVIDENCE"),
                "evidence_validation_score": getattr(c, "evidence_validation_score", 0),
                "answer_relevance_score": getattr(c, "answer_relevance_score", 0),
                "rationale": c.rationale,
                "evidence_ids": list(c.evidence_ids),
                "warnings": list(c.warnings),
            }
            for c in getattr(judgment, "claims", [])
        ]

        notify("agent4", "completed", {
            "judgment": judgment,
            "final_status": final_status,
            "timing_ms": timings["agent4"],
        })
        result = ResearchRun(
            request_id, question, final_status, judgment.answer, assessment, evidence,
            interpretation, verification, judgment, errors, None,
            evidence_validation_score=getattr(judgment, "evidence_validation_score", None),
            answer_relevance_score=getattr(judgment, "answer_relevance_score", None),
            claim_verdicts=claim_verdicts,
            **common_kwargs,
        )
        return finish(result)

    def _audit(self, run: ResearchRun) -> ResearchRun:
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        path = self.audit_dir / f"{run.request_id}.json"
        payload = _plain(run)
        # Do not bloat audit JSON with huge base64 PNG strings if unneeded; keep flag/metadata
        if isinstance(payload.get("structure_png_b64"), str) and len(payload["structure_png_b64"]) > 64000:
            payload["structure_png_b64"] = None
        payload["created_at"] = datetime.now(timezone.utc).isoformat()
        payload["audit_path"] = str(path)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
        return replace(run, audit_path=str(path))
