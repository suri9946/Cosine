# COSIN — Complete Architecture Upgrade Plan
**Version:** 2.1  
**Date:** 2026-11-28  
**Status:** UPDATED WITH USER DECISIONS — AWAITING FINAL APPROVAL BEFORE IMPLEMENTATION

---

## Table of Contents

1. [Current Architecture Discovered from Repository](#1-current-architecture-discovered-from-repository)
2. [Existing Working Features That Will Be Preserved](#2-existing-working-features-that-will-be-preserved)
3. [Required Architecture Changes](#3-required-architecture-changes)
4. [Agent-by-Agent Responsibilities](#4-agent-by-agent-responsibilities)
5. [Multi-Source Connector Design](#5-multi-source-connector-design)
6. [Data Contracts and Database Changes](#6-data-contracts-and-database-changes)
7. [Chemical Structure Validation and Visualization Design](#7-chemical-structure-validation-and-visualization-design)
8. [Judge Scoring and Verdict Design](#8-judge-scoring-and-verdict-design)
9. [Frontend Upgrade Plan](#9-frontend-upgrade-plan)
10. [Legacy Corpus Removal and Migration Plan](#10-legacy-corpus-removal-and-migration-plan)
11. [API Key and Environment Configuration](#11-api-key-and-environment-configuration)
12. [Exact Files and Directories Expected to Change](#12-exact-files-and-directories-expected-to-change)
13. [Dependencies to Install or Update](#13-dependencies-to-install-or-update)
14. [Implementation Phases in Execution Order](#14-implementation-phases-in-execution-order)
15. [Acceptance Criteria for Every Phase](#15-acceptance-criteria-for-every-phase)
16. [Testing and Validation Strategy](#16-testing-and-validation-strategy)
17. [Risks, Blockers, and Rollback Plan](#17-risks-blockers-and-rollback-plan)

---

## 1. Current Architecture Discovered from Repository

### 1.1 Overall Pipeline

The existing COSIN system is a **strictly linear, 4-stage pipeline** implemented in `agents/orchestrator.py`. Every user query passes through all four stages in order, with no routing or intent detection.

```
User Query
    │
    ▼
Stage 1 — KnowledgeAgent        (agents/knowledge_agent.py)
    │        BM25 + SentenceTransformer + RRF hybrid search
    │        Loads 589 chunks from local paracetamol PDF/XML corpus
    │
    ▼
Stage 2 — ChemistryPharmacologyAgent   (agents/chemistry_pharmacology_agent.py)
    │        ChemLLM-7B-Chat-GGUF:Q4_K_M via Ollama
    │        Formulates max 2 claims, each ≤25 words
    │
    ▼
Stage 3 — LiteratureVerificationAgent  (agents/literature_verification_agent.py)
    │        NCBI PubMed E-utilities + Europe PMC REST API
    │        Always prepends "(paracetamol OR acetaminophen) AND ..."
    │
    ▼
Stage 4 — JudgeAgent                   (agents/judge_agent.py)
    │        llama3.2:3b via Ollama
    │        Decisions: APPROVED / APPROVED_WITH_LIMITATIONS /
    │                   NEEDS_REVISION / NEEDS_MORE_EVIDENCE / ABSTAIN
    ▼
ResearchRun dataclass → JSON audit log → Streamlit UI
```

### 1.2 Data Flow

- **Entry point:** `cosin_app.py` → `get_system_orchestrator()` (cached with `@st.cache_resource`) → `orchestrator.run(question, on_progress=callback)`
- **Orchestrator:** `ResearchOrchestrator.run()` calls each agent in sequence; stage errors are caught individually and stored in `stage_errors` dict
- **Audit logs:** Written as atomic JSON to `data/processed/runs/<uuid>.json`
- **Progress updates:** `on_progress(stage, status, details)` callback triggers Streamlit re-renders

### 1.3 Corpus and Retrieval (Agent 1 — HARDCODED)

| Property | Current Value |
|---|---|
| Documents directory | `data/research/paracetamol/` (hardcoded) |
| Corpus size | 589 chunks from 128 PDF pages + XML |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Retrieval method | BM25 + cosine similarity + RRF (k=60) |
| Cache files | `corpus_chunks.pkl`, `corpus_embeddings_cache.npz` |
| Drug scope | Paracetamol / Acetaminophen / APAP only |
| Load time (cold) | ~85 seconds (embedding 589 chunks) |
| Load time (cached) | ~2.2 seconds |

The `DRUG_ALIASES` dict only maps `paracetamol` and `acetaminophen`. The `get_question_topic()`, `classify_passage()`, and `assess_evidence()` functions are paracetamol-specific. Any query about a different drug will silently fail or return irrelevant results.

### 1.4 Chemistry Agent (Agent 2)

- Model: `hf.co/ceafgnigguh123/ChemLLM-7B-Chat-GGUF:Q4_K_M` via Ollama
- Hardcoded `"drug_scope": "paracetamol"` in every prompt
- Maximum 2 claims per response, each ≤25 words — extremely restrictive
- Returns `InterpretationResult` dataclass with `claims` list

### 1.5 Literature Agent (Agent 3)

- Uses NCBI E-utilities (PubMed) with API key from `.env`
- Uses Europe PMC REST API
- Rate limiting with `threading.Lock`
- **Bug:** Query builder always prepends `(paracetamol OR acetaminophen) AND ...` — wrong for other drugs
- **Bug:** User-Agent header still says `BestLifeAI/1.0` — should be `COSIN/2.0`
- Returns `LiteratureVerificationResult` with `LiteratureRecord` and `ClaimVerification` lists

### 1.6 Judge Agent (Agent 4)

- Model: `llama3.2:3b` via Ollama
- Hardcoded AMPA/APABA/NAPQI pathway safeguard (paracetamol-specific toxicology)
- Returns `JudgeResult` with `ClaimJudgment` list
- Decision vocabulary: APPROVED, APPROVED_WITH_LIMITATIONS, NEEDS_REVISION, NEEDS_MORE_EVIDENCE, ABSTAIN
- **No numeric scores** — no Evidence Validation Score, no Answer Relevance Score
- One retry on JSON schema failure

### 1.7 Ollama Client

- File: `agents/ollama_client.py`
- Timeouts: 5s connect, 180s read
- `keep_alive` previously set to 15 minutes
- Verifies model availability before each chat call
- No retry on POST failures

### 1.8 Frontend (cosin_app.py + ui/)

| Component | File | Issue |
|---|---|---|
| Main app | `cosin_app.py` | Hardcodes "Paracetamol", "CC(=O)Nc1ccc(O)cc1", "589 indexed" in sidebar |
| Theme | `ui/theme.py` | Working; palette and CSS defined |
| Progress tracker | `ui/tracker.py` | Working; 4-stage tracker |
| Report | `ui/report.py` | Section 1-2 have hardcoded paracetamol facts (C₈H₉NO₂, 151.16 g/mol, Analgesic & Antipyretic) |
| Evidence panel | `ui/evidence.py` | Working; Local Corpus / External Literature tabs |
| History | `ui/history.py` | Working; reads audit JSON files |
| System status | `ui/system_status.py` | Working |
| Sources | `ui/sources.py` | Working |

No Workflow A (Research Assistant) vs Workflow B (Research Investigation) routing exists. All queries go through the full 4-stage pipeline even for simple factual lookups.

### 1.9 Existing Project Files

```
DrugCo/
├── agents/
│   ├── chemical_processing.py          # RDKit — 2D depictions, molecular props
│   ├── chemistry_pharmacology_agent.py # Agent 2 — ChemLLM via Ollama
│   ├── document_ingestion.py           # PDF/XML ingestion (paracetamol-specific)
│   ├── evaluate_agent1.py              # Benchmark runner
│   ├── evaluate_system.py              # System evaluation
│   ├── judge_agent.py                  # Agent 4 — llama3.2:3b via Ollama
│   ├── knowledge_agent.py              # Agent 1 — BM25+MiniLM+RRF (hardcoded)
│   ├── knowledge_graph.py              # NetworkX evidence graph builder
│   ├── literature_verification_agent.py# Agent 3 — PubMed + Europe PMC
│   └── ollama_client.py                # Shared Ollama HTTP client
├── data/
│   ├── processed/
│   │   ├── corpus_chunks.pkl           # CACHE — paracetamol-specific
│   │   ├── corpus_embeddings_cache.npz # CACHE — paracetamol-specific
│   │   ├── evidence_graph.json         # ARTIFACT — paracetamol-specific
│   │   ├── extraction_report.json      # ARTIFACT — paracetamol-specific
│   │   ├── fda_scan_ocr_review.json    # ARTIFACT — paracetamol-specific
│   │   └── runs/                       # KEEP — per-query audit records
│   └── research/
│       └── paracetamol/                # REMOVE — manually collected corpus
├── ui/
│   ├── evidence.py
│   ├── history.py
│   ├── report.py
│   ├── sources.py
│   ├── system_status.py
│   ├── theme.py
│   └── tracker.py
├── tests/                              # 51 passing tests
├── cosin_app.py                        # Streamlit entry point
├── requirements.txt
├── .env                                # Real credentials — gitignored
└── .streamlit/config.toml
```

---

## 2. Existing Working Features That Will Be Preserved

### 2.1 Preserved Without Modification

| Feature | File | Reason to Preserve |
|---|---|---|
| Ollama client with bounded timeouts | `agents/ollama_client.py` | Correctly handles connect/read timeouts |
| ChemLLM model binding | `agents/chemistry_pharmacology_agent.py` | Model integration works; scope hardcoding is the only issue |
| PubMed E-utilities integration | `agents/literature_verification_agent.py` | Working; rate limiting implemented |
| Europe PMC REST integration | `agents/literature_verification_agent.py` | Working |
| Judge decision logic | `agents/judge_agent.py` | Decision tree works; only score fields missing |
| Orchestrator stage error isolation | `agents/orchestrator.py` | Each stage's errors are caught separately |
| Atomic JSON audit logging | `agents/orchestrator.py` | Writes to `data/processed/runs/` |
| `on_progress` callback architecture | `agents/orchestrator.py` | Enables real-time Streamlit updates |
| `@st.cache_resource` for orchestrator | `cosin_app.py` | Prevents repeated heavy initialization |
| Theme palette and CSS | `ui/theme.py` | Professional design already in place |
| 4-stage progress tracker | `ui/tracker.py` | Functional; needs minor label upgrades |
| Evidence panel tabs | `ui/evidence.py` | Working UI structure |
| Research history browser | `ui/history.py` | Reads audit JSON files correctly |
| System status page | `ui/system_status.py` | Working |
| RDKit chemical processing | `agents/chemical_processing.py` | 2D depictions and molecular props needed |
| Streamlit config (fileWatcherType=none) | `.streamlit/config.toml` | Prevents torchvision watcher crash |
| `.gitignore` protecting `.env` | `.gitignore` | Credentials must stay out of Git |

### 2.2 Preserved and Upgraded

| Feature | Current Issue | Upgrade Action |
|---|---|---|
| Agent 3 PubMed query builder | Always prepends paracetamol | Generalize to use detected drug name |
| Agent 3 User-Agent header | Says `BestLifeAI/1.0` | Change to `COSIN/2.0` |
| Agent 1 BM25+MiniLM+RRF | Hardcoded to paracetamol | Replace corpus with live API calls |
| Agent 2 claim formulation | `drug_scope: paracetamol` | Accept dynamic drug name from routing |
| Agent 4 safeguard logic | NAPQI/AMPA pathway is paracetamol-only | Generalize or make compound-conditional |
| Sidebar scope info | Hardcoded | Display dynamically from query |
| `ui/report.py` sections 1-2 | Hardcoded paracetamol facts | Pull from live PubChem data |

---

## 3. Required Architecture Changes

### 3.1 New Top-Level Flow

```
User Query
    │
    ▼
Agent 0 — Intent Detection & Query Router
    │        Detects: compound name, intent type
    │        Routes to Workflow A or Workflow B
    │
    ├─── Workflow A: Research Assistant ──────────────────────────────┐
    │         (simple questions, chemical lookups, educational)        │
    │         → PubChem lookup → DailyMed label → format response      │
    │         Returns: CompoundSummary with structure image, props      │
    │                                                                   │
    └─── Workflow B: Research Investigation ──────────────────────────┘
              (hypotheses, proposed modifications, formulation changes)
              │
              ▼
         Agent 1 — Multi-Source Retrieval Orchestrator
              │    PubChem + PubMed abstracts + Europe PMC + DailyMed
              │    Returns: SourceRecord list (normalized contract)
              │
              ▼
         Agent 2 — ChemistryPharmacologyAgent (upgraded)
              │    Dynamic drug scope from Agent 0
              │    Claims mapped to SourceRecord citations
              │
              ▼
         Agent 3 — LiteratureVerificationAgent (upgraded)
              │    Generalized query builder (not paracetamol-only)
              │    Up to 5 verification attempts
              │
              ▼
         Agent 4 — JudgeAgent (upgraded)
                   Evidence Validation Score (0-100)
                   Answer Relevance Score (0-100)
                   Claim-level verdicts: SUPPORTED / CONTRADICTED /
                   MIXED / INSUFFICIENT_EVIDENCE / NOT_EVALUABLE
                   Final: APPROVED / APPROVED_WITH_LIMITATIONS /
                          NEEDS_REVISION / NEEDS_MORE_EVIDENCE / ABSTAIN
```

### 3.2 Key Principles of the Upgrade

1. **No local corpus** — All retrieval via live API calls to PubChem, PubMed, Europe PMC, DailyMed, and FDA Inactive Ingredients
2. **Any drug, any compound** — Not paracetamol-only; drug name extracted by Agent 0
3. **Source-grounded** — Every claim must cite a `SourceRecord` with provider, URL, retrieval timestamp, and content hash
4. **Researcher's claim unchanged** — Original hypothesis is preserved verbatim and never silently rewritten; AI-generated alternative hypotheses (if any) are labeled separately
5. **Scores are not probabilities** — Claim-level and overall EVS and ARS are transparent operational quality indicators, not truth probabilities or clinical accuracy measurements
6. **5-attempt verification** — Existing Agent 3 (PubMed + Europe PMC) is reused and retries up to 5 times with progressively adapted query strategies before returning final verdict
7. **Fast path for simple queries** — Workflow A bypasses Ollama and Agents 2–4 for simple factual and chemical lookups
8. **No unverified latency guarantees** — Response times will be measured and reported during Phase 7 validation rather than guaranteed upfront

---

## 4. Agent-by-Agent Responsibilities

### Agent 0 — Intent Detection and Query Router (NEW)

**File:** `agents/agent0_router.py`  
**Purpose:** Classify incoming query and extract structured parameters deterministically  
**Implementation:** **Rule-based only for the initial implementation** (no Ollama / LLM call). Uses deterministic pattern matching, chemical/pharmacology intent rules, and compound name extraction. An LLM fallback may be considered in a future iteration only if testing demonstrates a clear need.

**Responsibilities:**
- Extract compound name(s) from natural language query
- Classify intent: `COMPOUND_LOOKUP` | `MECHANISM_QUERY` | `HYPOTHESIS_TEST` | `FORMULATION_CHANGE` | `SAFETY_QUERY` | `GENERAL_EDUCATION` | `AMBIGUOUS`
- Route simple factual and chemical lookup queries (`COMPOUND_LOOKUP`, `GENERAL_EDUCATION`) to **Workflow A (Research Assistant)** without invoking Ollama
- Route hypothesis, formulation, mechanism, and safety queries (`HYPOTHESIS_TEST`, `FORMULATION_CHANGE`, `MECHANISM_QUERY`, `SAFETY_QUERY`) to **Workflow B (Research Investigation)**
- Produce `RouterResult` dataclass: `compound_name`, `intent_type`, `workflow`, `confidence`, `is_ambiguous`, `ambiguity_reason`, `routing_rationale`

**Safe Ambiguity Handling:**
- Ambiguous queries (e.g., mixed lookup + hypothesis cues, missing/unclear compound, or `confidence < ROUTER_CONFIDENCE_THRESHOLD`) must **never** be silently misclassified as a simple lookup.
- Ambiguous queries are flagged with `is_ambiguous=True` and `ambiguity_reason`, routed conservatively to **Workflow B** (or surfaced with a clear routing notice in the UI so the user knows why full investigation was chosen or can clarify their query).

---

### Agent 1 — Multi-Source Retrieval Orchestrator (MAJOR REWRITE)

**File:** `agents/knowledge_agent.py` (refactored)  
**Purpose:** Real multi-source retrieval orchestrator for any compound — not merely a flat collection of API calls  
**Removes:** All local corpus loading, BM25, embeddings (`SentenceTransformer`), PDF parsing

**Orchestrator Architecture & Responsibilities:**
1. **Source Selection:** Dynamically selects which source adapters to invoke based on `intent_type`, `workflow`, and query signals (e.g., PubChem + DailyMed for Workflow A lookups; PubChem + PubMed + Europe PMC + DailyMed + FDA Inactive Ingredients when formulation/excipient terms are present).
2. **Source Adapters:** Wraps each external provider behind a uniform adapter contract:
   - PubChem PUG REST & PUG-View (`pubchem_connector.py`)
   - DailyMed drug product labels (`dailymed_connector.py`, **required for MVP**)
   - PubMed & Europe PMC literature snippets (reusing existing `literature_verification_agent.py` retrieval utilities without duplicating Agent 3)
   - FDA Inactive Ingredients Database (`fda_inactive_ingredients.py`)
3. **Normalization:** Converts every heterogeneous adapter payload into a standardized `SourceRecord` with consistent metadata.
4. **Deduplication:** Deduplicates records across adapters using `content_hash`, canonical `pmid`/`pmc_id`/`pubchem_cid`, and normalized title+provider keys.
5. **Relevance Ranking:** Scores and ranks deduplicated `SourceRecord` items against the query, extracted compound name, and intent (e.g., exact compound match, section/provider authority, query term overlap) before selecting the top evidence set.
6. **Provenance Tracking:** Preserves full provenance on every record (`provider`, `source_url`, `retrieved_at`, `content_hash`, query/adapter metadata).
7. **Failure Handling:** Isolates per-adapter failures with bounded timeouts so one failing/unavailable source does not crash retrieval, and records structured `source_status` / `adapter_errors` (e.g., clearly reporting unavailable DailyMed labels).
- Returns `RetrievalResult` dataclass containing ranked `source_records`, `compound_data`, `source_status`, and `adapter_errors`.

**What is NOT removed:** `agents/chemical_processing.py` — RDKit still used for SMILES validation and 2D depiction rendering when PubChem image is unavailable.

---

### Agent 2 — ChemistryPharmacologyAgent (TARGETED UPGRADE)

**File:** `agents/chemistry_pharmacology_agent.py`  
**Changes:**
- Remove hardcoded `"drug_scope": "paracetamol"` — accept `compound_name` parameter
- Increase max claims from 2 to 5
- Increase max claim length from 25 words to 50 words
- Require each claim to cite a specific `SourceRecord` ID from Agent 1's results
- Add `compound_smiles` to prompt context for chemical reasoning

**Preserves:** ChemLLM model binding, `InterpretationResult` structure (extended), Ollama client usage

---

### Agent 3 — LiteratureVerificationAgent (TARGETED UPGRADE)

**File:** `agents/literature_verification_agent.py`  
**Changes:**
- Remove hardcoded `(paracetamol OR acetaminophen) AND ...` from query builder
- Replace with dynamic query: `({compound_name} OR {compound_aliases}) AND {claim_keywords}`
- Add compound alias resolution via PubChem synonyms (from Agent 1 results)
- Change User-Agent from `BestLifeAI/1.0` to `COSIN/2.0`
- Implement 5-attempt verification loop: each attempt uses a progressively broader query
- Add `attempt_count` and `query_history` to `LiteratureVerificationResult`

**Preserves:** All PubMed E-utilities code, all Europe PMC code, rate limiting, threading lock, NCBI_API_KEY/EMAIL from `.env`

---

### Agent 4 — JudgeAgent (MODERATE UPGRADE)

**File:** `agents/judge_agent.py`  
**Changes:**
- Add **claim-level** `evidence_validation_score` (0–100) and `answer_relevance_score` (0–100) to `ClaimJudgment`, plus transparent score rationale per claim
- Add overall/aggregate `evidence_validation_score` (0–100) and `answer_relevance_score` (0–100) to `JudgeResult`
- Add `claim_verdict` per claim: `SUPPORTED` | `CONTRADICTED` | `MIXED` | `INSUFFICIENT_EVIDENCE` | `NOT_EVALUABLE`
- Replace hardcoded NAPQI/AMPA pathway check with compound-conditional safety check (from Agent 1 compound class)
- Update prompt to include claim-level and overall scores in JSON schema
- Scores definition:
  - **EVS (Evidence Validation Score):** 0–100 — measures how well the retrieved literature corroborates each claim (claim-level EVS) and the claim set overall. 0 = contradicted by sources; 100 = strongly supported with multiple independent sources.
  - **ARS (Answer Relevance Score):** 0–100 — measures how directly each claim and the overall evidence address the original researcher hypothesis/question. 0 = unrelated; 100 = directly addresses the specific question posed.
  - **Scores are transparent operational quality indicators only.** They must NOT be presented as the probability that a claim is true, nor as a measure of clinical accuracy.
  - High scores do NOT override contradictory evidence. If sources contradict, verdict is CONTRADICTED or MIXED regardless of score.
  - The researcher's original hypothesis is preserved verbatim and never silently rewritten.

**Preserves:** All decision logic, `JudgeResult` and `ClaimJudgment` dataclasses (extended), Ollama client usage, one retry on schema failure

---

### Workflow A — Research Assistant (NEW PATHWAY)

**Not a separate agent file** — implemented as a function in `agents/orchestrator.py`  
**Purpose:** Fast factual responses for compound lookups without full 4-stage pipeline

**Returns:**
- Compound name, IUPAC name, molecular formula, molecular weight
- SMILES string
- 2D structure image (PNG from PubChem or RDKit-rendered)
- Brief pharmacological summary from PubChem annotations
- DailyMed label summary (indications, warnings)
- All sources cited

**Does NOT run:** Agent 2 (ChemLLM), Agent 3 (literature verification), Agent 4 (judge)

---

## 5. Multi-Source Connector Design

### 5.1 PubChem PUG REST Connector

**File:** `agents/retrieval/pubchem_connector.py`  
**Base URL:** `https://pubchem.ncbi.nlm.nih.gov/rest/pug`  
**Authentication:** None required

**Operations:**
```python
# CID lookup by name
GET /compound/name/{name}/cids/JSON

# Properties
GET /compound/cid/{cid}/property/MolecularFormula,MolecularWeight,
    IUPACName,CanonicalSMILES,IsomericSMILES,XLogP,TPSA,
    HBondDonorCount,HBondAcceptorCount/JSON

# 2D structure PNG
GET /compound/cid/{cid}/PNG  (returns image bytes)

# Synonyms (for alias resolution in Agent 3)
GET /compound/cid/{cid}/synonyms/JSON
```

**Caching:** In-memory LRU cache (functools.lru_cache) keyed by compound name + CID. Cache TTL: session lifetime (not persisted to disk — avoids stale data).

**Error handling:** Returns `None` fields on HTTP error; logs warning; does not raise.

---

### 5.2 PubChem PUG-View Connector

**File:** `agents/retrieval/pubchem_connector.py` (same file, separate functions)  
**Base URL:** `https://pubchem.ncbi.nlm.nih.gov/rest/pug_view`  
**Authentication:** None required

**Operations:**
```python
# Pharmacology section
GET /data/compound/{cid}/JSON?heading=Pharmacology+and+Biochemistry

# Safety and hazards
GET /data/compound/{cid}/JSON?heading=Safety+and+Hazards
```

---

### 5.3 DailyMed Connector (Required for MVP)

**File:** `agents/retrieval/dailymed_connector.py`  
**Base URL:** `https://dailymed.nlm.nih.gov/dailymed/services`  
**Authentication:** None required

**Operations:**
```python
# Search for drug labels
GET /v2/spls.json?drug_name={name}&pagesize=3

# Retrieve full label for SPL set ID
GET /v2/spls/{setid}.json
```

**Sections extracted:** INDICATIONS AND USAGE, WARNINGS, CLINICAL PHARMACOLOGY, DOSAGE AND ADMINISTRATION, DRUG INTERACTIONS

**Unavailable Labels & Provenance:**
- If no matching SPL exists (e.g., investigational compound, non-FDA drug, or unapproved chemical), return an explicit `label_status="UNAVAILABLE"` with a clear explanation rather than failing silently.
- Preserve full source attribution on every retrieved label section: SPL `setid`, product title, DailyMed URL (`https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={setid}`), and retrieval timestamp.
- On network/HTTP error, record structured error status in `adapter_errors` and log warning without crashing the pipeline.

---

### 5.4 PubMed Connector (EXISTING — Upgraded)

**File:** `agents/literature_verification_agent.py` (existing, upgraded)  
**No new file needed** — upgrade in place

**Key change:** `_build_pubmed_query(claim, compound_name, compound_aliases)` replaces hardcoded paracetamol logic

---

### 5.5 Europe PMC Connector (EXISTING — Upgraded)

**File:** `agents/literature_verification_agent.py` (existing, upgraded)  
**No new file needed** — upgrade in place

**Key change:** Query uses `compound_name` passed from Agent 0, not hardcoded

---

### 5.6 FDA Inactive Ingredients Database

**File:** `agents/retrieval/fda_inactive_ingredients.py`  
**Source:** Downloadable CSV from FDA website (loaded once at startup, cached in memory)  
**URL:** `https://www.fda.gov/media/72916/download` (no API key required)  
**Use case:** Formulation composition queries — look up which inactive ingredients appear in approved formulations

**Note:** This is a downloadable dataset (~6MB CSV), not a REST API. Downloaded at first use and cached to `data/processed/fda_inactive_ingredients.csv`.

---

### 5.7 Source Record (Normalized Data Contract)

**File:** `agents/retrieval/source_record.py`

```python
@dataclass(frozen=True)
class SourceRecord:
    record_id: str          # UUID
    provider: str           # "pubchem" | "pubmed" | "europepmc" | "dailymed" | "fda_inactive"
    source_url: str         # Direct URL to the source
    title: str              # Paper title / compound name / label section
    content: str            # Extracted text snippet (≤500 chars)
    compound_name: str      # Compound this record relates to
    pmid: str | None        # PubMed ID if applicable
    pmc_id: str | None      # PMC ID if applicable
    pubchem_cid: int | None # PubChem CID if applicable
    retrieved_at: str       # ISO-8601 timestamp
    content_hash: str       # SHA-256 of content for integrity
```

---

## 6. Data Contracts and Database Changes

### 6.1 ResearchRun Dataclass (Upgraded)

Add to existing `ResearchRun` in `agents/orchestrator.py`:

```python
@dataclass(frozen=True)
class ResearchRun:
    # --- EXISTING FIELDS (unchanged) ---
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
    stage_timings_ms: dict[str, int]

    # --- NEW FIELDS ---
    workflow: str               # "A" | "B"
    compound_name: str          # Detected compound from Agent 0
    compound_cid: int | None    # PubChem CID
    compound_smiles: str | None # Canonical SMILES
    compound_formula: str | None
    compound_mw: float | None   # Molecular weight
    structure_png_b64: str | None  # Base64 PNG for display
    source_records: list[dict]  # Normalized, deduplicated, ranked SourceRecord list
    source_status: dict[str, str] | None   # Per-adapter status (e.g., dailymed: AVAILABLE/UNAVAILABLE/ERROR)
    evidence_validation_score: int | None  # Overall 0-100 from Agent 4
    answer_relevance_score: int | None     # Overall 0-100 from Agent 4
    claim_verdicts: list[dict] | None      # Per-claim verdict + claim-level EVS/ARS + rationale
    router_result: dict | None             # Agent 0 output (includes is_ambiguous, routing_rationale)
    intent_type: str | None               # Detected intent
```

### 6.2 Audit Log Format (Backward Compatible)

New fields added to JSON audit files. Old files remain valid — new fields default to `None` when loading.

### 6.3 No Database

No SQL or vector database is introduced. All state remains in:
- In-memory session (Streamlit session_state)
- JSON audit files in `data/processed/runs/`
- In-memory LRU caches for API responses

---

## 7. Chemical Structure Validation and Visualization Design

### 7.1 Structure Sources (Priority Order)

1. **PubChem PNG** (preferred): `GET /compound/cid/{cid}/PNG` — returns official 2D depiction
2. **RDKit render from SMILES** (fallback): If PubChem PNG unavailable, use existing `agents/chemical_processing.py` with RDKit to render from canonical SMILES
3. **Text fallback**: If neither available, display SMILES string in a monospace code block

### 7.2 New UI Component

**File:** `ui/structure_view.py`

```python
def render_compound_card(run: ResearchRun) -> None:
    """Display compound identity card with structure image."""
    # Shows: compound name, formula, MW, SMILES, 2D structure PNG
    # Source cited below image
```

Displayed in:
- **Workflow A results** — primary content
- **Workflow B report** — in Section 1 (replacing hardcoded paracetamol facts)

### 7.3 SMILES Validation

Before rendering, validate SMILES with RDKit:
```python
from rdkit import Chem
mol = Chem.MolFromSmiles(smiles)
if mol is None:
    # Flag as invalid; do not render
```

### 7.4 Display Rules

- Structure image displayed at 300×300px maximum
- Always show source citation below image: "Source: PubChem CID {cid}"
- Never display a structure without a source citation
- If compound not found in PubChem, show "Structure unavailable — compound not found in PubChem" (do not invent a structure)

---

## 8. Judge Scoring and Verdict Design

### 8.1 Evidence Validation Score (EVS) — 0 to 100

**What it measures:** Degree to which retrieved literature sources support the claims made by Agent 2.

**Scoring rubric (in judge prompt):**
| Range | Meaning |
|---|---|
| 90-100 | Multiple independent peer-reviewed sources directly support all claims |
| 70-89 | At least one peer-reviewed source supports each major claim |
| 50-69 | Some claims supported, others have limited evidence |
| 30-49 | Minimal supporting evidence; significant gaps |
| 10-29 | Little or no supporting evidence found |
| 0-9 | Claims contradicted by retrieved sources |

### 8.2 Answer Relevance Score (ARS) — 0 to 100

**What it measures:** How directly the evidence and claims address the original research question.

**Scoring rubric (in judge prompt):**
| Range | Meaning |
|---|---|
| 90-100 | Evidence directly and completely addresses the specific question |
| 70-89 | Evidence mostly addresses the question with minor gaps |
| 50-69 | Evidence partially addresses the question |
| 30-49 | Evidence is related but does not directly address the question |
| 0-29 | Evidence is tangential or does not address the question |

### 8.3 Score Safety Constraints

These rules are enforced in the judge prompt AND in post-processing:

1. **Scores do NOT override contradictory evidence.** If sources contradict claims, claim_verdict = CONTRADICTED regardless of score values.
2. **Scores must NOT be presented as accuracy, probability of truth, or clinical reliability.**
3. **High EVS + contradictory literature** → EVS is capped at 40, verdict is NEEDS_REVISION.
4. **If 5 verification attempts all fail** (no literature found) → EVS = 0, ARS = 0, verdict = NEEDS_MORE_EVIDENCE. Final answer is returned with explanation.
5. Scores are rounded integers. No decimals.

### 8.4 Claim-Level Verdict Vocabulary

| Verdict | Meaning |
|---|---|
| `SUPPORTED` | Literature directly corroborates this claim |
| `CONTRADICTED` | Literature directly contradicts this claim |
| `MIXED` | Some sources support, some contradict |
| `INSUFFICIENT_EVIDENCE` | Insufficient literature found to evaluate |
| `NOT_EVALUABLE` | Claim is not a falsifiable scientific assertion |

### 8.5 Final Verdict Vocabulary (Unchanged from Current)

APPROVED | APPROVED_WITH_LIMITATIONS | NEEDS_REVISION | NEEDS_MORE_EVIDENCE | ABSTAIN

---

## 9. Frontend Upgrade Plan

### 9.1 Workflow A — Research Assistant UI

**New section in `cosin_app.py`:** When Agent 0 routes to Workflow A, display:
- Compound identity card (`ui/structure_view.py`) with 2D structure image (PubChem PNG or RDKit fallback, or explicit "Structure unavailable" state)
- Molecular properties table (formula, MW, SMILES, XLogP, TPSA)
- Pharmacological summary (from PubChem PUG-View)
- DailyMed label summary (indications, warnings, with SPL source attribution — or an explicit "DailyMed product label unavailable for this compound" notice when not found)
- All sources with URLs and retrieval timestamps
- Note: "This is a factual lookup (Research Assistant). For hypothesis verification, rephrase as a scientific claim."

### 9.2 Workflow B — Research Investigation UI

**Upgraded sections:**

**Section 1 — Compound Identity** (`ui/report.py`):
- Remove hardcoded paracetamol facts
- Pull `compound_name`, `compound_formula`, `compound_mw`, `compound_smiles` from `ResearchRun`
- Render `ui/structure_view.py` compound card

**Section 2 — Original Researcher Hypothesis & Routing** (`ui/report.py`):
- Display original researcher question/hypothesis verbatim (never paraphrased or rewritten)
- Display detected intent type, compound, and routing rationale (including ambiguity notice if `is_ambiguous=True`)
- If AI-generated alternative hypotheses are shown, label them explicitly and separately from the researcher's original claim

**Section 3+ — Claim-Level Verdicts, EVS/ARS & Evidence** (`ui/report.py`):
- Each claim shows:
  - `claim_verdict` badge: SUPPORTED (green) / CONTRADICTED (red) / MIXED (amber) / INSUFFICIENT_EVIDENCE (grey) / NOT_EVALUABLE (blue-grey)
  - **Claim-level EVS (0–100)** and **Claim-level ARS (0–100)** with transparent rationale and cited `SourceRecord` IDs
- Overall EVS and ARS displayed as simple numerical badges, not as bar charts or percentage probability indicators
- Disclaimer beneath scores: "These scores indicate evidence quality and query relevance, not the clinical truth or probability of the claim."
- Explicit partial-failure / unavailable-source notices when any adapter (e.g., DailyMed or Europe PMC) returned `UNAVAILABLE` or `ERROR`

### 9.3 Sidebar Upgrade (`cosin_app.py`)

Replace static "Active Target Scope" card:
- If a query has been run: Show detected compound name, CID, formula, and active workflow (`A` or `B`) dynamically
- If no query yet: Show "Submit a research query to begin" placeholder
- Remove hardcoded "Paracetamol", "CC(=O)Nc1ccc(O)cc1", "589 indexed"

### 9.4 Progress Tracker Upgrade (`ui/tracker.py`)

Add Agent 0 as a pre-stage indicator and handle all execution states (`WAITING`, `RUNNING`, `COMPLETED`, `SKIPPED`, `NEEDS_ATTENTION`, `ERROR`):
- Stage 0: Rule-Based Intent Detection & Routing (shows selected workflow and ambiguity flag if any)
- Stage 1–4: Existing stages (Workflow B only)
- For Workflow A: show Stage 0 + "Research Assistant" retrieval/formatting state (Agents 2–4 clearly marked as bypassed/skipped)

### 9.5 Sources Page Upgrade (`ui/sources.py`)

Replace static paracetamol source list with:
- Dynamic list of `SourceRecord` items from the last run
- Each source: provider name, title, URL (clickable), content hash, retrieval timestamp
- Filter by provider: PubChem | PubMed | Europe PMC | DailyMed | FDA
- Source health/status summary (showing `AVAILABLE`, `UNAVAILABLE`, or `ERROR` per adapter)

---

## 10. Legacy Corpus Removal and Migration Plan

### 10.1 Files to Delete

| Path | Reason |
|---|---|
| `data/research/paracetamol/` (entire directory) | Manually collected paracetamol-only PDF/XML corpus; no longer used after Agent 1 rewrite |
| `data/processed/corpus_chunks.pkl` | Paracetamol corpus cache; becomes invalid after corpus removal |
| `data/processed/corpus_embeddings_cache.npz` | Paracetamol embeddings; becomes invalid after corpus removal |
| `data/processed/evidence_graph.json` | Built from local corpus; no longer applicable |
| `data/processed/extraction_report.json` | PDF ingestion artifact; no longer applicable |
| `data/processed/fda_scan_ocr_review.json` | OCR review artifact; replaced by live DailyMed API |

### 10.2 Files to Keep

| Path | Reason |
|---|---|
| `data/processed/runs/` | Per-query audit records; independent of corpus |
| `data/evaluation/` | Benchmark cases; useful for regression testing |
| `agents/chemical_processing.py` | RDKit still used for SMILES-to-image rendering |

### 10.3 Code to Refactor in knowledge_agent.py

| Code | Action |
|---|---|
| `DOCUMENTS_DIR = PROJECT_ROOT / "data" / "research" / "paracetamol"` | Remove |
| `load_documents()` method | Remove (replace with API calls) |
| `BM25Okapi` initialization | Remove |
| `SentenceTransformer` loading | Remove |
| `corpus_chunks.pkl` / `corpus_embeddings_cache.npz` cache logic | Remove |
| `DRUG_ALIASES` dict (paracetamol-only) | Remove; replace with PubChem synonym lookup |
| `get_question_topic()` | Remove; replaced by Agent 0 intent detection |
| `classify_passage()` | Remove; local corpus classification not needed |
| `assess_evidence()` | Remove; replaced by `JudgeAgent` EVS scoring |

### 10.4 Code to Retire

| File | Action |
|---|---|
| `agents/document_ingestion.py` | Retire — PDF ingestion no longer needed; keep file but remove imports from orchestrator |
| `agents/knowledge_graph.py` | Retire — NetworkX graph was built from local corpus; keep file but remove imports |

### 10.5 Backup Strategy

1. **Verify Git Tracking Before Any Deletion:** Run `git ls-files` on `data/research/paracetamol/` and all `data/processed/` caches/artifacts (`corpus_chunks.pkl`, `corpus_embeddings_cache.npz`, `evidence_graph.json`, `extraction_report.json`, `fda_scan_ocr_review.json`) to confirm every file is tracked in Git history.
2. **Local Backup Safeguard:** If any target file is untracked or ignored by `.gitignore` (or as an extra local safeguard), create and verify a separate local backup archive outside the deleted paths (e.g., `backups/legacy_paracetamol_backup_<timestamp>.zip`, gitignored) before deleting any file.
3. **Safe Deletion Sequence:**
   - Inspect `git status` and staged files; verify `.env` and credentials are never tracked or staged.
   - Commit any pending code/plan changes safely (explicit staging, no blind `git add -A`).
   - Delete corpus and cache files.
   - Inspect `git status` and staged changes, then commit deletion with message `"chore: remove paracetamol-only corpus and caches (replaced by live API retrieval)"`.

---

## 11. API Key and Environment Configuration

### 11.1 Current `.env` Variables & Credential Hygiene

```dotenv
NCBI_API_KEY=<redacted — stored only in local .env>
NCBI_EMAIL=<redacted — stored only in local .env>
NCBI_TOOL=BestLifeAI         # → Update to: NCBI_TOOL=COSIN
OLLAMA_BASE_URL=http://localhost:11434
```

> **Credential Hygiene Rule:** Never place real or partial API keys in documentation, plans, or `.env.example`. Always verify `.env` is untracked (`git ls-files .env` is empty) before any commit or push. If a real key was ever committed to a public repository, rotate/revoke it immediately at NCBI (`https://www.ncbi.nlm.nih.gov/account/`).

### 11.2 New `.env` Variables (No New API Keys Required)

| Variable | Default | Required? | Notes |
|---|---|---|---|
| `NCBI_API_KEY` | (existing) | Optional | Higher PubMed rate limits |
| `NCBI_EMAIL` | (existing) | Yes | NCBI politeness requirement |
| `NCBI_TOOL` | `COSIN` | Yes | Update from `BestLifeAI` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Yes | Local Ollama endpoint |
| `PUBCHEM_CACHE_SIZE` | `128` | No | LRU cache size for PubChem responses |
| `ROUTER_CONFIDENCE_THRESHOLD` | `0.5` | No | Agent 0 routing confidence threshold |
| `MAX_VERIFICATION_ATTEMPTS` | `5` | No | Agent 3 retry attempts |

**PubChem:** No API key required. Free public REST API.  
**Europe PMC:** No API key required.  
**DailyMed:** No API key required. Public NIH REST API.  
**FDA Inactive Ingredients:** No API key required. Public downloadable dataset.

### 11.3 `.env.example` Update

The `.env.example` file must be updated to reflect new variables with safe placeholder values. The real `.env` file remains gitignored and must NOT be committed.

---

## 12. Exact Files and Directories Expected to Change

### 12.1 Files Significantly Modified

| File | Type of Change | Priority |
|---|---|---|
| `agents/orchestrator.py` | Add Agent 0 routing; Workflow A bypass; 5-attempt loop; new ResearchRun fields | P0 |
| `agents/knowledge_agent.py` | Major rewrite as Multi-Source Retrieval Orchestrator; remove all corpus logic | P0 |
| `agents/chemistry_pharmacology_agent.py` | Remove paracetamol hardcoding; dynamic drug scope; increase claim limits | P1 |
| `agents/literature_verification_agent.py` | Generalize query builder; update User-Agent; 5-attempt loop | P1 |
| `agents/judge_agent.py` | Add EVS + ARS scores; claim-level verdicts; compound-conditional safeguard | P1 |
| `cosin_app.py` | Workflow A/B routing display; dynamic sidebar; remove hardcoded paracetamol info | P1 |
| `ui/report.py` | Remove hardcoded paracetamol facts; dynamic compound card; claim verdict badges; score display | P1 |
| `ui/tracker.py` | Add Stage 0 (intent detection); Workflow A single-step display | P2 |
| `ui/sources.py` | Dynamic SourceRecord display; provider filter | P2 |
| `.env.example` | Add new variables; update NCBI_TOOL placeholder | P0 |
| `requirements.txt` | Pin streamlit; remove rank-bm25 and sentence-transformers if no longer needed | P1 |

### 12.2 New Files to Create

| File | Purpose |
|---|---|
| `agents/agent0_router.py` | Intent Detection and Query Routing |
| `agents/retrieval/__init__.py` | Package init |
| `agents/retrieval/source_record.py` | Normalized SourceRecord dataclass |
| `agents/retrieval/pubchem_connector.py` | PubChem PUG REST + PUG-View |
| `agents/retrieval/dailymed_connector.py` | DailyMed label retrieval |
| `agents/retrieval/fda_inactive_ingredients.py` | FDA dataset loader |
| `ui/structure_view.py` | Chemical structure visualization component |

### 12.3 Files Deleted

| Path | Reason |
|---|---|
| `data/research/paracetamol/` | Legacy corpus |
| `data/processed/corpus_chunks.pkl` | Legacy cache |
| `data/processed/corpus_embeddings_cache.npz` | Legacy embeddings |
| `data/processed/evidence_graph.json` | Legacy artifact |
| `data/processed/extraction_report.json` | Legacy artifact |
| `data/processed/fda_scan_ocr_review.json` | Legacy artifact |

### 12.4 Files Unchanged

All test files in `tests/` remain. Some tests will need updating as part of Phase 5 (testing), but no test files are deleted.

Files left as-is: `ui/theme.py`, `ui/evidence.py`, `ui/history.py`, `ui/system_status.py`, `agents/ollama_client.py`, `agents/chemical_processing.py`, `.streamlit/config.toml`, `run_cosin.bat`, `run_cosin.ps1`.

---

## 13. Dependencies to Install or Update

### 13.1 Current `requirements.txt`

```
numpy
scikit-learn
rank-bm25
sentence-transformers
langchain-core
langchain-community
langchain-text-splitters
pypdf
requests
python-dotenv
rdkit==2026.9.1
pypdfium2
Pillow
```

### 13.2 Changes Required

| Package | Action | Reason |
|---|---|---|
| `rank-bm25` | **Remove from requirements** | No longer used after corpus removal |
| `sentence-transformers` | **Remove from requirements & uninstall from `.venv312`** | No longer used after corpus removal; uninstall ONLY after verifying zero active COSIN imports/dependencies |
| `langchain-community` | **Remove from requirements** | Only used for `PyPDFLoader` (corpus ingestion) |
| `langchain-text-splitters` | **Remove from requirements** | Only used for corpus chunking |
| `pypdf` | **Remove from requirements** | PDF loading for corpus |
| `pypdfium2` | **Remove from requirements** | PDF loading for corpus |
| `langchain-core` | **Keep** | Still used for `Document` dataclass in some places; review |
| `streamlit` | **Add explicit pin** | Pin to installed version to prevent upgrade surprises |
| `cachetools` | **Consider** | For more flexible TTL-based API caching (optional; functools.lru_cache sufficient) |

### 13.3 No Major New Dependencies

PubChem, Europe PMC, DailyMed, FDA dataset — all accessed via `requests` (already installed).  
RDKit — already installed (`rdkit==2026.9.1`).  
Pillow — already installed (for image rendering).  
No new ML models required.

### 13.4 Confirm Streamlit Version

```bash
.venv312\Scripts\python.exe -c "import streamlit; print(streamlit.__version__)"
```

Pin this exact version in `requirements.txt`.

---

## 14. Implementation Phases in Execution Order

### Phase 0 — Pre-Implementation Safety Snapshot & Verification

1. **Credential & Tracking Audit:**
   - Run `git status` and `git ls-files .env` to confirm `.env` and any credential files are untracked and ignored.
   - Verify no real or partial API keys exist in tracked docs, `.env.example`, or `COSIN_UPGRADE_PLAN.md`.
2. **Legacy Corpus & Cache Tracking Audit:**
   - Run `git ls-files` on `data/research/paracetamol/` and all `data/processed/` caches/artifacts to confirm they are tracked in Git.
   - If any file is untracked or ignored, create and verify a separate local backup archive before Phase 2 deletion.
3. **Safe Staging & Commit (never blind `git add -A`):**
   - Stage only explicitly intended files (`git add <explicit-paths>`), inspect `git status` and `git diff --cached --name-only`, confirm `.env` and credentials are absent, then commit `"chore: pre-upgrade snapshot before corpus removal"` and push `origin main`.
4. **Baseline Test Check:**
   - Verify all 51 existing tests pass before starting Phase 1.

### Phase 1 — New Infrastructure and Source Contracts (1-2 hours)

**Goal:** Create new connector files and normalized data contract without touching existing agents.

1. Create `agents/retrieval/__init__.py`
2. Create `agents/retrieval/source_record.py` with `SourceRecord` dataclass
3. Create `agents/retrieval/pubchem_connector.py` with PubChem PUG REST functions
4. Create `agents/retrieval/dailymed_connector.py` with DailyMed functions
5. Create `agents/retrieval/fda_inactive_ingredients.py`
6. Create `agents/agent0_router.py` with intent detection
7. Create `ui/structure_view.py` with compound card renderer
8. Run: `python -c "from agents.retrieval.pubchem_connector import lookup_compound; print(lookup_compound('aspirin'))"` — confirm JSON returned
9. Update `.env.example`

**Acceptance:** New files importable; PubChem returns valid response for test compound

### Phase 2 — Legacy Corpus Removal (30 min)

**Goal:** Remove paracetamol corpus and cache files from disk.

1. Commit current state (Phase 1 work)
2. Delete: `data/research/paracetamol/` (entire directory)
3. Delete: `data/processed/corpus_chunks.pkl`
4. Delete: `data/processed/corpus_embeddings_cache.npz`
5. Delete: `data/processed/evidence_graph.json`
6. Delete: `data/processed/extraction_report.json`
7. Delete: `data/processed/fda_scan_ocr_review.json`
8. Commit: `"chore: remove paracetamol-only corpus and caches (replaced by live API retrieval)"`

**Acceptance:** Deleted files gone; `data/processed/runs/` and `data/evaluation/` untouched

### Phase 3 — Agent 1 Rewrite as Multi-Source Retrieval Orchestrator

**Goal:** Replace corpus-based retrieval with a real multi-source retrieval orchestrator (source selection, adapters, normalization, deduplication, relevance ranking, provenance, failure handling); preserve orchestrator interface.

1. Rewrite `agents/knowledge_agent.py` as `KnowledgeAgent` orchestrating the Phase 1 connector adapters (PubChem, DailyMed [required for MVP], PubMed/Europe PMC via Agent 3 utilities, FDA Inactive Ingredients)
2. Implement source selection by `intent_type`/`workflow`, normalization to `SourceRecord`, deduplication (`content_hash`/IDs), relevance ranking, provenance tracking, and per-adapter failure isolation
3. Preserve `KnowledgeAgent` class name and `retrieve(question, compound_name)` method signature (so orchestrator still works)
4. Remove all BM25, `SentenceTransformer`, PDF loading code
5. Remove import of `document_ingestion`, `knowledge_graph`
6. Add `RetrievalResult` dataclass containing ranked `source_records`, `compound_data`, `source_status`, `adapter_errors`
7. Update `agents/orchestrator.py` to pass `compound_name` and `intent_type` from Agent 0 to Agent 1
8. Verify with a live retrieval check for `aspirin` and an unavailable-label compound

**Acceptance:** `KnowledgeAgent` retrieves, normalizes, deduplicates, and ranks `SourceRecord` items with full provenance and cleanly reports unavailable labels without crashing.

### Phase 4 — Agent Upgrades

**Goal:** Upgrade Agents 2, 3, 4 to be drug-agnostic and add new features.

1. **Agent 2 upgrade:** Remove `drug_scope: paracetamol` hardcoding; accept `compound_name` parameter; increase claim limits
2. **Agent 3 upgrade (reuse existing):** Generalize query builder; update User-Agent; implement 5-attempt loop without duplicating PubMed agent
3. **Agent 4 upgrade:** Add claim-level and overall EVS + ARS, `claim_verdict` fields, and transparent rationale; update JSON schema in prompt; replace hardcoded NAPQI safeguard; preserve original researcher hypothesis verbatim
4. **Orchestrator upgrade:** Add rule-based Agent 0 routing (no Ollama for Workflow A); Workflow A bypass; pass compound data through pipeline; update `ResearchRun` dataclass

**Acceptance:** Pipeline runs end-to-end for "What is the mechanism of action of aspirin?" and returns a verdict with claim-level EVS/ARS.

### Phase 5 — Frontend Upgrade

**Goal:** Update all UI components to display new data, states, and visualizations, and remove hardcoded paracetamol content.

1. Update `cosin_app.py` sidebar: remove hardcoded compound info; add dynamic display
2. Update `ui/report.py`: remove hardcoded paracetamol facts; add `ui/structure_view.py` compound card; display original hypothesis verbatim, claim-level EVS/ARS, and partial-failure notices
3. Update `ui/tracker.py`: add Stage 0 indicator and Workflow A/B states
4. Update `ui/sources.py`: dynamic `SourceRecord` display with provenance and adapter status
5. Add Workflow A result display to `cosin_app.py` (including DailyMed unavailable-label state)

**Acceptance:** App launches, sidebar shows no hardcoded paracetamol info, Workflow A displays compound card + structure + provenance, Workflow B displays all upgraded report sections.

### Phase 6 — Dependency Cleanup, Uninstall & Verification

1. **Verify zero active dependencies:** Search entire codebase (`agents/`, `ui/`, `cosin_app.py`, active `tests/`) to confirm no active COSIN functionality imports or depends on `sentence_transformers`, `rank_bm25`, `langchain_community`, `langchain_text_splitters`, `pypdf`, or `pypdfium2`
2. Remove those obsolete packages from `requirements.txt` and add pinned `streamlit` version
3. **Uninstall `sentence-transformers`** from `.venv312` (`pip uninstall -y sentence-transformers`)
4. Run `.venv312\Scripts\pip.exe install -r requirements.txt --dry-run` to confirm dependency consistency
5. Re-run tests and verify `cosin_app.py` imports cleanly after uninstalling `sentence-transformers`
6. Commit updated requirements

### Phase 7 — Test Suite Update and Validation (1-2 hours)

1. Update existing tests that referenced corpus loading or paracetamol-specific logic
2. Add tests for Agent 0 router
3. Add tests for PubChem connector
4. Add tests for DailyMed connector
5. Run full test suite: `python -m pytest tests/ -v`
6. Run end-to-end test for Workflow A: aspirin lookup
7. Run end-to-end test for Workflow B: hypothesis about aspirin mechanism

### Phase 8 — Safe Git Push and Documentation Update

1. Update `README.md` to reflect new architecture
2. Update `ARCHITECTURE.md`
3. Inspect `git status`, explicitly stage intended files (never blind `git add -A`), inspect `git diff --cached --name-only`, and confirm `.env` and credentials are not tracked or staged
4. Commit `"feat: COSIN v2.0 — multi-drug support, live API retrieval, Workflow A/B routing"` and push `origin main`

---

## 15. Acceptance Criteria for Every Phase

| Phase | Acceptance Criteria |
|---|---|
| Phase 0 | `git status` & `git ls-files .env` confirm no credentials tracked/staged; legacy corpus & caches verified tracked (or locally backed up & verified); 51 tests pass; safe snapshot push succeeds |
| Phase 1 | All new files importable; `lookup_compound('aspirin')` returns non-empty JSON; DailyMed connector passes when returning a valid label OR when cleanly reporting `UNAVAILABLE` with attribution; `RouterResult` dataclass instantiates |
| Phase 2 | `data/research/paracetamol/` does not exist; `data/processed/corpus_chunks.pkl` does not exist; `data/processed/runs/` still exists and contains audit files; backup verified |
| Phase 3 | `KnowledgeAgent().retrieve('mechanism of action', 'aspirin')` returns ≥3 ranked, deduplicated `SourceRecord` items with provenance; unavailable labels handled cleanly; app imports without error |
| Phase 4 | `orchestrator.run('What is the mechanism of action of aspirin?')` returns a `ResearchRun` with `workflow='B'`, `compound_name='aspirin'`, preserved original question, claim-level + overall `evidence_validation_score` and `answer_relevance_score`; Workflow A queries run without Ollama |
| Phase 5 | Streamlit app loads at localhost:8501 without error; sidebar shows no hardcoded "Paracetamol"; Workflow A query "What is aspirin?" renders compound card with 2D structure and DailyMed attribution/unavailable state |
| Phase 6 | Zero codebase references to `sentence_transformers` / `rank_bm25`; `sentence-transformers` uninstalled from `.venv312`; `pip install -r requirements.txt --dry-run` succeeds; tests & app import pass after uninstall |
| Phase 7 | All updated tests pass; DailyMed tests pass for both valid-label and `UNAVAILABLE` cases; end-to-end Workflow A and Workflow B tests pass with measured timings recorded |
| Phase 8 | `git status` & staged-file check confirm no credentials; `git push` succeeds; README reflects v2.0; ARCHITECTURE.md updated |

---

## 16. Testing and Validation Strategy

### 16.1 Existing Tests (Keep and Update)

| Test File | Update Needed |
|---|---|
| `tests/test_orchestrator.py` | Update to use new `ResearchRun` fields; remove paracetamol-specific assertions |
| `tests/test_chemistry_pharmacology_agent.py` | Remove hardcoded `drug_scope` paracetamol assertion |
| `tests/test_literature_verification_agent.py` | Add test for generalized query builder |
| `tests/test_judge_agent.py` | Add assertions for EVS, ARS, claim_verdict in output |
| `tests/test_question_topic_detection.py` | Redirect to Agent 0 router tests |
| `tests/test_cosin_frontend.py` | Remove hardcoded paracetamol sidebar assertions |
| `tests/test_ollama_client.py` | No change needed |

### 16.2 New Tests to Write

| Test File | Purpose |
|---|---|
| `tests/test_agent0_router.py` | Verify intent detection and routing for 10 query types |
| `tests/test_pubchem_connector.py` | Mock HTTP; verify CID lookup, properties, PNG fetch |
| `tests/test_dailymed_connector.py` | Mock HTTP + live check; verify tests pass when a valid label is retrieved OR when connector cleanly reports `UNAVAILABLE` (do not require every compound to have a label) |
| `tests/test_source_record.py` | Verify dataclass, content hashing |
| `tests/test_knowledge_agent_v2.py` | Verify multi-source retrieval returns SourceRecords |

### 16.3 End-to-End Validation Queries

| Query | Expected Workflow | Expected Outcome |
|---|---|---|
| "What is aspirin?" | A | Compound card with structure, formula, MW |
| "What is the molecular formula of ibuprofen?" | A | C₁₃H₁₈O₂, 2D structure displayed |
| "Does paracetamol cause liver damage in overdose?" | B | Full 4-stage pipeline; NAPQI pathway evidence |
| "Adding a fluorine group to aspirin improves anti-inflammatory activity" | B | Hypothesis verification with claim verdicts |
| "What are the inactive ingredients in Tylenol?" | A/B | DailyMed label data returned |
| "Metformin reduces glucose absorption in the gut" | B | Multi-drug; Agent 1 retrieves metformin data |

### 16.4 Measured Performance Benchmarks (To Be Verified in Phase 7)

No fixed response-time SLA is guaranteed prior to implementation. During Phase 7 validation, actual wall-clock timings will be measured and recorded for:

| Operation | Measurement Goal |
|---|---|
| Workflow A (compound lookup, no Ollama) | Measure end-to-end latency and verify fast path avoids LLM overhead |
| Agent 0 (rule-based intent detection) | Measure routing latency (expected sub-second, to be verified) |
| Agent 1 (multi-source retrieval orchestrator) | Measure live API fan-out, ranking, and timeout behavior |
| Workflow B full pipeline | Measure end-to-end latency including Ollama stages |
| App startup (cold, no corpus load) | Measure startup time after removing local corpus & embeddings |

---

## 17. Risks, Blockers, and Rollback Plan

### 17.1 Risks

| Risk | Probability | Impact | Mitigation |
|---|---|---|---|
| PubChem API rate limit hit during development testing | Medium | Low | Use `functools.lru_cache`; add small delays between test calls |
| DailyMed drug name not found (novel/generic names) | High | Medium | Fuzzy name matching; fall back to PubChem synonyms |
| Agent 0 misclassifies hypothesis as simple lookup | Medium | High | Default to Workflow B on low-confidence routing |
| Ollama ChemLLM times out on longer prompts (claim limit increased) | Medium | Medium | Keep 180s read timeout; test with 5-claim prompt before shipping |
| PubMed rate limiting with 5-attempt retry loop | Low | Medium | Existing threading.Lock and sleep intervals prevent this |
| Agent 4 JSON schema failure on new EVS/ARS fields | Medium | Low | Existing retry logic handles this; fallback: use 0 for scores |
| `sentence-transformers` / `rank-bm25` still imported somewhere | Low | High | Grep all files before removing from requirements.txt |
| Data in `data/processed/runs/` relies on old `ResearchRun` fields | Low | Low | New fields default to None; backward compatible JSON loading |

### 17.2 Blockers

| Blocker | Condition | Resolution |
|---|---|---|
| Ollama not running | `llama3.2:3b` or `ChemLLM` model not loaded | Start Ollama before running app; `ollama serve` |
| Network access unavailable | PubChem/PubMed/DailyMed unreachable from sandbox | Run app outside sandbox (BypassSandbox: true for startup) |
| `NCBI_EMAIL` missing from `.env` | PubMed requests will be blocked | Ensure `.env` has valid email |

### 17.3 Rollback Plan

The rollback strategy is entirely Git-based. Because all phases commit before destructive changes:

**Rollback to any phase:**
```bash
git log --oneline        # Find the commit before the failing phase
git checkout <commit>    # Restore to that state
```

**Corpus restore after Phase 2:**
```bash
git checkout HEAD~1 -- data/research/paracetamol/
git checkout HEAD~1 -- data/processed/corpus_chunks.pkl
git checkout HEAD~1 -- data/processed/corpus_embeddings_cache.npz
```

**Full rollback to pre-upgrade state:**
```bash
git checkout <pre-upgrade-snapshot-commit>
```

The original working `cosin_app.py` with the paracetamol corpus is preserved in Git history and can be restored completely.

### 17.4 Approved User Decisions & Requirements

| Decision / Requirement | Approved Choice |
|---|---|
| `sentence-transformers` & BM25/embeddings cleanup | **Uninstall** from `.venv312` and remove from `requirements.txt`, **only after verifying** no active COSIN functionality depends on it; back up legacy corpus before deletion; verify app & tests after cleanup |
| Agent 0 routing strategy | **Rule-based only** for initial implementation (no Ollama for Workflow A); conservative handling of ambiguous queries (never silently misclassify); LLM fallback deferred unless testing shows need |
| DailyMed connector | **Required for MVP**; implement and test as part of multi-source retrieval; clearly handle unavailable labels and preserve source attribution |
| Agent 3 (PubMed) reuse | **Reuse existing Agent 3**; do not create a duplicate PubMed agent |
| Agent 1 architecture | Real **Retrieval Orchestrator** (source selection, adapters, normalization, deduplication, relevance ranking, provenance, failure handling) |
| Latency guarantees | **No fixed SLA guaranteed** upfront; measure and report verified timings during Phase 7 |
| Hypothesis & scoring transparency | Preserve original researcher hypothesis verbatim; implement **claim-level EVS and ARS** transparently |
| Frontend completeness | Complete all approved frontend visualizations and states |
| Execution discipline | Follow approved plan phase by phase; no skipped tasks or unverified completion claims; report blockers explicitly |

---

*This plan is specific to the actual COSIN repository at `C:\Users\Surendra Babu\Downloads\DrugCo` as discovered by direct inspection of all source files and updated with the user's confirmed decisions.*

*Implementation will not begin until the user explicitly approves this updated plan.*
