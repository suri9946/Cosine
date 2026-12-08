# COSIN — Scientific Drug Research & Evidence Analysis Platform

> **COSIN** (Co-Scientist Investigation Platform) is a multi-drug, source-grounded scientific research and hypothesis verification platform. It combines deterministic query routing, live biomedical API orchestration, chemical structure validation, and local open-weight language models under strict fail-closed verification rules.

---

## Implementation Status Overview (Verified Against Codebase)

| Component | Status | Verified Reality in Codebase |
|---|---|---|
| **Agent 0 — Query Router** (`agents/agent0_router.py`) | **PARTIALLY IMPLEMENTED** | Deterministic rule-based router extracts a single `compound_name`, classifies 7 intents, flags ambiguity, and routes Workflow A/B. Multi-compound extraction, comparisons, drug combinations, parent/modification, target/pathway, and experimental context extraction are **PLANNED**. |
| **Workflow A — Research Assistant** (`agents/orchestrator.py`, `ui/report.py`) | **IMPLEMENTED (Basic)** / **PARTIALLY IMPLEMENTED (Enhanced)** | Retrieves PubChem properties + 2D PNG (RDKit fallback) + DailyMed label without Ollama. `InChIKey`, structured toxicity context (dose/exposure/route/species/duration/endpoint), multi-compound comparison, and paper figure attribution are **PLANNED**. |
| **Agent 1 — Retrieval Orchestrator** (`agents/knowledge_agent.py`) | **IMPLEMENTED (Flat Multi-Source)** / **PLANNED (Adaptive)** | Orchestrates PubChem, DailyMed, PubMed, Europe PMC, and FDA IID with `SourceRecord` normalization, deduplication, ranking, and error isolation. Direct-evidence-first -> individual-compound -> related-work -> KG-guided fallback and Evidence-Gap Controller are **PLANNED**. |
| **Knowledge Graph** (`agents/knowledge_graph.py`) | **PARTIALLY IMPLEMENTED (Legacy Stub)** | Currently 68 lines of plain-dict lexical matching hardcoded to `drug:paracetamol` and disconnected from Agent 1 and the UI (does not yet use NetworkX). Multi-drug source-backed NetworkX KG with provenance and traversal is **PLANNED**. |
| **Agent 2 — Chemistry & Pharmacology** (`agents/chemistry_pharmacology_agent.py`) | **IMPLEMENTED** | `ChemLLM-7B-Chat-GGUF:Q4_K_M` via Ollama generates up to 5 evidence-bound claims citing `SourceRecord` IDs. 12-section structured summary and direct/indirect evidence fields are **PLANNED**. |
| **Agent 3 — Literature Verification** (`agents/literature_verification_agent.py`) | **IMPLEMENTED** | Reuses NCBI PubMed E-utilities and Europe PMC REST with rate limiting and up to 5 adaptive query attempts. Explicit counter-evidence search, independent hypothesis search, and supporting/contradicting/neutral grouping are **PLANNED**. |
| **Agent 4 — Scientific Judge** (`agents/judge_agent.py`) | **IMPLEMENTED** | `llama3.2:3b` proposes source-linked claim outcomes, RS component assessments, and a seven-item study audit. Python validates provenance and calculates versioned RS and DS; incomplete verification, unresolved mixed evidence, or audit gaps block approval. Legacy EVS/ARS remain readable for older runs. |
| **Frontend & Visualizations** (`cosin_app.py`, `ui/`) | **IMPLEMENTED (v2.0)** / **PLANNED (v3.0)** | Streamlit app with dynamic sidebar, Stage 0–4 tracker, 2D structure card (`ui/structure_view.py`), Workflow A/B reports, source provenance viewer, and audit history. Interactive KG viewer, 17-section Workflow B report, toxicity tables, and figure attribution are **PLANNED**. |
| **Automated Unit Tests** (`tests/`) | **IMPLEMENTED** | 60 unit tests pass (`unittest discover`). Benchmark ablation suite and v3.0 KG/multi-compound tests are **PLANNED** / **NOT YET VERIFIED**. |

---

## Current Implemented Flow (v2.0)

```mermaid
flowchart TD
    Q[User Query] --> A0[Agent 0: Rule-Based Intent Router]
    A0 -->|COMPOUND_LOOKUP / GENERAL_EDUCATION| WFA[Workflow A: Research Assistant - No Ollama]
    A0 -->|HYPOTHESIS / FORMULATION / MECHANISM / SAFETY / AMBIGUOUS| WFB[Workflow B: Research Investigation]

    WFA --> A1A[Agent 1: PubChem + DailyMed Adapters]
    A1A --> UIA[Compound Card + 2D Structure + Label Status + Sources]

    WFB --> A1B[Agent 1: Multi-Source Retrieval Orchestrator]
    A1B -->|Normalized, Deduplicated & Ranked SourceRecords| A2[Agent 2: ChemLLM-7B Claims]
    A2 -->|Evidence-Bound Claims| A3[Agent 3: PubMed & Europe PMC - Up to 5 Attempts]
    A3 -->|Independent Search Paths & Records| A4[Agent 4: Scientific Judge - RS, DS & Study Audit]
    A4 -->|Verdicts & Audit JSON| UIB[Structured Report + Evidence + Telemetry]
```

## Planned Enhancement Flow (v3.0 — Pending Approval)

- **Agent 0:** Extract all compounds, synonyms, parent/modification pairs, excipients, biological endpoints, targets/pathways, experimental context, and comparison/combination intent.
- **Agent 1 (Direct-Evidence-First + KG-Guided Discovery):**
  1. Direct hypothesis evidence search (combination, modification, formulation, or endpoint).
  2. Individual compound investigation (separate records per compound).
  3. Related scientific work prioritized by endpoint, target, and experimental model.
  4. NetworkX Knowledge-Graph-Guided discovery when evidence gaps remain (strict source provenance; no co-occurrence treated as causal interaction).
  5. Evidence-Gap Controller producing a complete `EvidencePackage`.
- **Agents 2–4 & Frontend:** 12-part structured summary (Agent 2), separate hypothesis, per-claim, and counter-evidence searches (Agent 3), evidence-backed component assessments and mandatory scientific study audit (Agent 4), and Workflow B report + interactive NetworkX KG visualization.

---

## How to Run the Current Application

1. Start Ollama (for Workflow B investigations; Workflow A runs without Ollama):
   ```powershell
   ollama serve
   ```
2. Launch Streamlit from the repository root:
   ```powershell
   .\run_cosin.ps1
   ```
   Or directly:
   ```powershell
   .\.venv312\Scripts\streamlit.exe run cosin_app.py --server.fileWatcherType=none --server.port 8501
   ```
3. Run the automated unit tests:
   ```powershell
   .\.venv312\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
   ```

## Environment Configuration

Copy `.env.example` to `.env` (never commit `.env`):
```dotenv
NCBI_API_KEY=your_ncbi_api_key_here
NCBI_EMAIL=your_email@example.com
NCBI_TOOL=COSIN
OLLAMA_BASE_URL=http://localhost:11434
PUBCHEM_CACHE_SIZE=128
ROUTER_CONFIDENCE_THRESHOLD=0.5
MAX_VERIFICATION_ATTEMPTS=5
```

## Scientific & Clinical Disclaimer

COSIN is a scientific research and evidence-analysis aid. Agent 3 keeps original-hypothesis, per-Agent-2-claim, and counter-evidence searches separate in the run audit. RS (`agent4_alignment_v1`) is a weighted evidence-alignment rubric, not a probability of truth. DS is calculated as `100 × (SUPPORTED + 0.5 × PARTIALLY_SUPPORTED) / (SUPPORTED + PARTIALLY_SUPPORTED + CONTRADICTED)`. `MIXED_EVIDENCE` is reported separately, excluded from that denominator, and blocks approval. A mandatory source audit checks compound identity, modification or combination, endpoint, model/species, study type, measured outcomes, and conclusion scope against the original study. Neither scores nor retrieved evidence establish clinical accuracy, regulatory approval, or medical safety.
