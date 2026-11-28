# COSIN v2.0 Architecture

Status: **COSIN v2.0 implemented and verified.** Multi-drug, live-API, source-grounded architecture with Workflow A (Research Assistant) and Workflow B (Research Investigation).

## System Overview

```mermaid
flowchart LR
  U[User Query] --> UI[Streamlit UI: cosin_app.py]
  UI --> O[ResearchOrchestrator]
  O --> A0[Agent 0: Rule-Based Intent Router]
  A0 -->|Workflow A: Lookup| A1A[Agent 1: PubChem + DailyMed]
  A1A --> UI
  A0 -->|Workflow B: Investigation| A1[Agent 1: Multi-Source Retrieval Orchestrator]
  A1 --> AD[PubChem / DailyMed / PubMed / Europe PMC / FDA IID]
  A1 --> A2[Agent 2: ChemistryPharmacologyAgent - ChemLLM 7B]
  A2 --> A3[Agent 3: LiteratureVerificationAgent - PubMed & Europe PMC up to 5 attempts]
  A3 --> A4[Agent 4: JudgeAgent - Llama 3.2 3B with Claim-Level EVS & ARS]
  A4 --> UI
```

## Component Responsibilities

### Agent 0 — Deterministic Rule-Based Intent Router (`agents/agent0_router.py`)
- Extracts compound names and classifies intent (`COMPOUND_LOOKUP`, `GENERAL_EDUCATION`, `MECHANISM_QUERY`, `HYPOTHESIS_TEST`, `FORMULATION_CHANGE`, `SAFETY_QUERY`, `AMBIGUOUS`).
- Routes simple factual/chemical lookups to **Workflow A** without invoking Ollama.
- Routes hypotheses, formulations, mechanisms, safety queries, and ambiguous inputs conservatively to **Workflow B**.

### Agent 1 — Multi-Source Retrieval Orchestrator (`agents/knowledge_agent.py`)
- Replaces the legacy local paracetamol corpus with live API orchestration:
  1. **Source Selection:** Selects adapters based on `workflow`, `intent_type`, and query cues.
  2. **Source Adapters:** `pubchem_connector.py`, `dailymed_connector.py` (MVP required, explicit `AVAILABLE`/`UNAVAILABLE`/`ERROR` handling), `fda_inactive_ingredients.py`, and reused `LiteratureVerificationAgent` PubMed/Europe PMC search utilities.
  3. **Normalization:** All adapter payloads normalize into `SourceRecord` (`agents/retrieval/source_record.py`) with SHA-256 content hashes and timestamps.
  4. **Deduplication & Relevance Ranking:** Deduplicates by PMID, PMC ID, content hash, and provider+title, then ranks by query overlap, compound match, and provider priority.
  5. **Provenance & Failure Handling:** Isolates per-adapter errors and reports `source_status` transparently.

### Agent 2 — Chemistry & Pharmacology Agent (`agents/chemistry_pharmacology_agent.py`)
- Uses `hf.co/ceafgnigguh123/ChemLLM-7B-Chat-GGUF:Q4_K_M` via Ollama.
- Drug-agnostic (`compound_name`, `compound_smiles`), up to 5 evidence-bound claims citing `SourceRecord` IDs.

### Agent 3 — Literature Verification Agent (`agents/literature_verification_agent.py`)
- Preserves and upgrades the existing PubMed (NCBI E-utilities) and Europe PMC connector.
- Drug-agnostic query builder with PubChem synonym expansion and up to 5 adaptive verification attempts.

### Agent 4 — Scientific Judge Agent (`agents/judge_agent.py`)
- Uses `llama3.2:3b` via Ollama.
- Emits claim-level verdicts (`SUPPORTED`, `CONTRADICTED`, `MIXED`, `INSUFFICIENT_EVIDENCE`, `NOT_EVALUABLE`), claim-level and overall **Evidence Validation Score (EVS 0–100)** and **Answer Relevance Score (ARS 0–100)**, with fail-closed anti-contradiction safeguards.

## Orchestration & Audit (`agents/orchestrator.py`)
- Preserves the researcher's original hypothesis verbatim, tracks per-stage timings (`agent0`–`agent4`, `total`), and writes atomic JSON audit logs to `data/processed/runs/`.
