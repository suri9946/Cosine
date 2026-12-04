# COSIN — v3.0 Enhancement & Scientific Research Architecture Plan
**Version:** 3.0  
**Date:** 2026-12-04  
**Status:** PLANNING ONLY — AWAITING EXPLICIT `PROCEED` APPROVAL

---

## 1. Verified Implemented Baseline (Inspected from Source)

| Component | File(s) | Verified Current State |
|---|---|---|
| **Agent 0** | `agents/agent0_router.py` | Deterministic rule-based router; extracts **single** `compound_name`; routes `COMPOUND_LOOKUP` / `GENERAL_EDUCATION` to Workflow A (no Ollama) and `HYPOTHESIS_TEST` / `FORMULATION_CHANGE` / `MECHANISM_QUERY` / `SAFETY_QUERY` / `AMBIGUOUS` to Workflow B. |
| **Agent 1** | `agents/knowledge_agent.py` | Multi-source orchestrator over `pubchem_connector.py`, `dailymed_connector.py`, `fda_inactive_ingredients.py`, and reused Agent 3 PubMed/Europe PMC search; normalizes to `SourceRecord`, deduplicates, ranks, and isolates adapter errors. Runs a single flat pass; no direct-first -> individual -> related -> KG fallback or Evidence-Gap Controller. |
| **Knowledge Graph** | `agents/knowledge_graph.py` | **Legacy 68-line stub**: plain Python `dict` (does not use `networkx`), hardcoded to `drug:paracetamol` and 6 lexical `CONCEPTS`, `"scientific_assertion": False`, no traversal, and **disconnected** from Agent 1 and UI. |
| **Agent 2** | `agents/chemistry_pharmacology_agent.py` | `ChemLLM-7B-Chat-GGUF:Q4_K_M` via Ollama; drug-agnostic; emits up to 5 claims citing `evidence_id`. No 12-part structured summary or `contradicting_source_ids` / `evidence_directness`. |
| **Agent 3** | `agents/literature_verification_agent.py` | NCBI PubMed E-utilities + Europe PMC REST; rate-limited; up to 5 query attempts. Does not yet run dedicated counter-evidence or independent hypothesis searches, nor classify supporting/contradicting/neutral records. |
| **Agent 4** | `agents/judge_agent.py` | `llama3.2:3b` via Ollama; claim-level verdicts (`SUPPORTED`, `CONTRADICTED`, `MIXED`, `INSUFFICIENT_EVIDENCE`, `NOT_EVALUABLE`), claim-level & overall EVS/ARS (0–100), anti-contradiction caps. |
| **Orchestrator** | `agents/orchestrator.py` | Runs Stage 0 + Workflow A or B, writes atomic JSON audit logs to `data/processed/runs/`. |
| **Frontend** | `cosin_app.py`, `ui/` | Light-themed Streamlit app with dynamic sidebar, Stage 0–4 tracker, RDKit/PubChem 2D structure card (`ui/structure_view.py`), Workflow A/B reports (`ui/report.py`), `ui/sources.py`, `ui/evidence.py`, `ui/history.py`, `ui/system_status.py`. |
| **Tests** | `tests/` | **60/60 unit tests pass** (`unittest discover`). |

---

## 2. Preserved Components (No Duplicate Replacements)

- **Models & Transport:** `ChemLLM-7B-Chat-GGUF:Q4_K_M` (Agent 2), `llama3.2:3b` (Agent 4), `agents/ollama_client.py`.
- **Rule-Based Agent 0:** Deterministic routing (no LLM added to Agent 0).
- **Existing Agent 3:** `LiteratureVerificationAgent` PubMed + Europe PMC integration (upgraded in place, never duplicated).
- **Existing Connectors & RDKit:** `pubchem_connector.py`, `dailymed_connector.py`, `fda_inactive_ingredients.py`, `source_record.py`, `chemical_processing.py`, `ui/structure_view.py`.
- **Streamlit UI & Audit Logs:** Light scientific theme, navigation, progress callbacks, and `data/processed/runs/` atomic JSON persistence.

---

## 3. Planned Enhancements by Component

### 3.1 Agent 0 — Rich Query Understanding (`agents/agent0_router.py`)
- Extend `RouterResult` to preserve `original_query` verbatim and extract:
  - `compounds: list[str]` (retain all compounds; never drop secondary compounds), `compound_synonyms: dict[str, list[str]]`
  - `parent_compound: str | None`, `proposed_modification: str | None`
  - `excipients: list[str]`, `proposed_effects: list[str]`, `targets_pathways: list[str]`, `experimental_context: list[str]`, `requested_outputs: list[str]`
  - `comparison_requested: bool`, `combination_requested: bool`
- Recognize intents: `COMPOUND_LOOKUP`, `TOXICITY_LOOKUP`, `GENERAL_EDUCATION`, `MECHANISM_QUERY`, `COMPOUND_COMPARISON`, `DRUG_COMBINATION`, `HYPOTHESIS_TEST`, `CHEMICAL_MODIFICATION`, `FORMULATION_CHANGE`, `SAFETY_QUERY`, `AMBIGUOUS`.
- Distinguish factual toxicity lookups (`TOXICITY_LOOKUP` -> Workflow A) from uninvestigated safety hypotheses (`SAFETY_QUERY` -> Workflow B).

### 3.2 Workflow A — Intelligent Scientific Information Assistant (`agents/orchestrator.py`, `ui/report.py`, `agents/retrieval/pubchem_connector.py`)
- Add `InChIKey` extraction in `pubchem_connector.py` and `ResearchRun`.
- Support multi-compound comparison in Workflow A (`COMPOUND_COMPARISON` when asking for chemical property comparisons).
- Extract and preserve structured **toxicity context** (`dose`, `exposure`, `route`, `species`, `duration`, `endpoint`) from PubChem Safety & DailyMed Warnings without inventing any universal toxicity score.
- Display relevant scientific references, retrieval dates, direct URLs, and paper figure metadata/attribution where available.

### 3.3 Agent 1 — Direct-Evidence-First + KG-Guided Retrieval (`agents/knowledge_agent.py`)
Refactor `KnowledgeAgent` into a 4-tier adaptive retrieval pipeline with an **Evidence-Gap Controller**:
1. **Tier 1 — Direct Hypothesis Search:** Search combinations (`X AND Y`, `X AND Y AND Z`), chemical modifications (parent + derivative + target/activity), or formulations (active + excipient + dissolution/stability).
2. **Tier 2 — Individual Compound Investigation:** Resolve every compound separately via PubChem + DailyMed + pharmacology/safety literature.
3. **Tier 3 — Related Scientific Work:** Search shared targets, pathways, experimental models, and endpoints (not mere compound-name co-occurrence).
4. **Tier 4 — Knowledge-Graph-Guided Discovery:** Triggered by the Evidence-Gap Controller when direct/compound coverage has gaps:
   - Locate compound nodes in the upgraded NetworkX KG -> traverse documented biological relationships (targets, enzymes, receptors, pathways, diseases, metabolites, endpoints) -> generate targeted PubMed/Europe PMC queries -> connect retrieved papers back to the graph.
5. **Evidence Prioritization & `EvidencePackage`:** Prioritize into 6 tiers (exact experimental hypothesis -> same compounds/related endpoints -> direct comparison/combination -> individual compounds on same targets -> related compounds/mechanisms -> indirect pathway evidence). Emit `EvidencePackage` with `coverage_report`, `missing_information`, `supporting_findings`, `contradicting_findings`, `neutral_findings`, `graph_paths`, and `relevance_rationale`.

### 3.4 Knowledge Graph Upgrade (`agents/knowledge_graph.py`)
- Upgrade from the 68-line paracetamol-only dict stub to a **NetworkX `MultiDiGraph`** (`networkx` added to `requirements.txt` upon `PROCEED`).
- Node types: `compound`, `gene`, `protein`, `target`, `enzyme`, `receptor`, `pathway`, `disease`, `metabolite`, `endpoint`, `publication`.
- Edge provenance contract (mandatory on every edge): `subject`, `relation`, `object`, `source_id`, `source_url`, `evidence_passage`, `experimental_model`, `species`, `evidence_type` (`direct_experimental` | `indirect_mechanistic` | `computational` | `contradictory` | `unverified`), `verification_status`.
- Strictly forbid treating paper co-occurrence as a confirmed biological interaction or graph paths as proof of combination efficacy.

### 3.5 Agent 2 — Structured Scientific Evidence Summary (`agents/chemistry_pharmacology_agent.py`)
- Preserve `ChemLLM-7B-Chat-GGUF:Q4_K_M`.
- Produce a **12-part structured summary** (original hypothesis, entities, papers discovered, what each investigated, methods/models, observed results, supporting findings, contradicting findings, inconclusive findings, mechanisms/relationships, direct vs. indirect distinction, limitations/unresolved questions).
- Extend claims with `supporting_source_ids`, `contradicting_source_ids`, `experimental_context`, `evidence_directness`, and `limitations`.
- Pass the structured summary to **both** Agent 3 and Agent 4 (Agent 4 waits for Agent 3 verification).

### 3.6 Agent 3 — Independent Literature Verification (`agents/literature_verification_agent.py`)
- Preserve NCBI PubMed + Europe PMC integration (no duplicate agent).
- Accept original hypothesis + Agent 2 summary + claims + compound synonyms + endpoints.
- Independently construct queries for each material claim, the original hypothesis, and **counter-evidence** across up to 5 progressive attempts.
- Classify retrieved publications per claim into `supporting_publications`, `contradicting_publications`, and `neutral_publications` with abstract excerpts, models, and limitations.

### 3.7 Agent 4 — Final Scientific Judge (`agents/judge_agent.py`)
- Preserve `llama3.2:3b` and deterministic fail-closed rules.
- Evaluate source fidelity (did Agent 2 accurately represent sources?), compound identity, experimental model compatibility, direct vs. indirect evidence, and overgeneralization.
- Compute claim-level and overall EVS/ARS with transparent rationale; **do not** artificially force ARS=0 solely because direct evidence is missing—explicitly distinguish `low_relevance`, `missing_retrieval`, `unavailable_score`, `incomplete_evidence`, and `contradictory_evidence`.

### 3.8 Frontend Enhancements (`cosin_app.py`, `ui/`)
- **Workflow A UI:** Compound identity card (with `InChIKey`), 2D structure (PubChem preferred, RDKit fallback), structured toxicity context table, regulatory DailyMed status, references, and figure attribution.
- **Workflow B 17-Section Report (`ui/report.py`):** Full investigation view covering verbatim hypothesis, entities, retrieval strategy, direct/individual findings, KG investigation & relationships, Agent 2 summary, Agent 3 verification, supporting/contradicting evidence, comparisons, claim verdicts, EVS/ARS, final assessment, limitations, and references.
- **Interactive Knowledge Graph View (`ui/graph_view.py`):** Visualize NetworkX nodes/edges with distinct styling for `direct_experimental`, `indirect_mechanistic`, `computational`, and `contradictory` edges, plus edge click/selection inspection showing source URL and evidence passage.

### 3.9 Benchmark & Ablation Evaluation (`agents/evaluate_system.py`, `data/evaluation/`)
- Expand benchmark dataset to cover all 12 query categories and 5 ablation configurations (No-RAG LLM, Conventional RAG, RAG without KG fallback, COSIN without Agent 3, Full COSIN).

---

## 4. Dependencies & Credentials

- **New dependency (to install only after `PROCEED`):** `networkx` (for `agents/knowledge_graph.py`).
- **Credentials:** Existing `.env` (`NCBI_API_KEY`, `NCBI_EMAIL`, `NCBI_TOOL=COSIN`, `OLLAMA_BASE_URL`) is reused. PubChem, DailyMed, Europe PMC, and FDA IID require **no** API keys.

---

## 5. Risks & Rollback Strategy

- **Risks:** Live API rate limits (mitigated by existing rate-limiting & LRU caching), ChemLLM context length with 12-part summary (mitigated by bounded `EvidencePackage` top-K and `max_tokens` tuning), and `networkx` graph bloat (mitigated by per-run bounded subgraphs).
- **Rollback:** Pre-implementation Git snapshot before code edits; all existing unit tests kept green at every milestone.
