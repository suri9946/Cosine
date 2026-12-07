# COSIN v3.0 — Scientific Validation Bug Report

**Date:** 2026-12-04
**Reproduction Query:** `"Adding a fluorine group to aspirin improves anti-inflammatory activity."`
**Original Failing Audit Log:** `data/processed/runs/e7d4face5ddc45029e6380d748eb2481.json`
**Post-Fix Live Audit Log:** `data/processed/runs/12af445d4d1149a8938331c54afb6a34.json`

---

## 1. Confirmed Root Causes (From Audit JSON & Code Inspection)

1. **No cross-run contamination — current-run irrelevant retrieval caused the off-topic claim:**
   - In `e7d4face5ddc45029e6380d748eb2481.json`, Agent 1's query `"aspirin" AND "anti-inflammatory activity"` returned 5 papers where aspirin was merely a positive control/comparator (including *Verbascum sinaiticum* methanolic root extract, *Sulodexide*, *Curcumin-derived diarylpentanoids*, and *Podocarpus neriifolius*).
   - All 5 were tagged `evidence_tier="direct_hypothesis"` simply because they originated from `_build_direct_queries`.
2. **Broken `EvidenceCoverage` & Blocked KG Fallback (`agents/knowledge_agent.py`):**
   - `_evaluate_coverage` checked `any(r.evidence_tier == "direct_hypothesis" ...)`, causing `direct_evidence_found=True` and `sufficiency_status="SUFFICIENT"` on unrelated positive-control papers, which skipped Knowledge Graph fallback (`graph_fallback_triggered=False`).
3. **Incomplete Modification Semantics (`agents/agent0_router.py`):**
   - Agent 0 extracted `parent_compound="aspirin"` and `proposed_modification="fluorine"`, but did not extract `modification_position` (`"unspecified"`), `comparator` (`"aspirin"`), or `structure_resolution_status` (`"unresolved_underspecified"`).
4. **Unconstrained Agent 2 Claim Generation (`agents/chemistry_pharmacology_agent.py`):**
   - Agent 2 had no relevance filter over `IRRELEVANT_EVIDENCE` / `COMPOUND_MENTION_ONLY` and no hypothesis-to-claim / claim-to-source alignment check, allowing ChemLLM to formulate an off-topic claim about *Verbascum sinaiticum* while citing valid current-run `evidence_ids`.
5. **Blind Off-Topic Verification (`agents/literature_verification_agent.py`):**
   - Agent 3 queried PubMed/Europe PMC for Agent 2's *Verbascum sinaiticum* claim (`RECORDS_FOUND`, 18 records) without checking relevance to the original hypothesis.
6. **Agent 4 Verdict Inconsistency & Endpoint Drift (`agents/judge_agent.py`):**
   - In `e7d4face5ddc45029e6380d748eb2481.json`, Claim `a2-1` simultaneously held `decision="APPROVED"` and `claim_verdict="NOT_EVALUABLE"` with `evidence_ids=[]` and a rationale referencing *"medication safety and efficacy"* rather than *anti-inflammatory activity*.
7. **Misleading Structure Display (`ui/structure_view.py`, `agents/retrieval/dailymed_connector.py`, `agents/orchestrator.py`):**
   - Ordinary aspirin (CID `2244`) was displayed without indicating it is the **Parent Compound Only** with an **unresolved derivative structure**.
   - Additionally, DailyMed `drug_name=aspirin` matched `"NON-ASPIRIN"` tablet titles, and `orchestrator.py` omitted `relevance_category` when serializing `evidence` dicts for Agent 2.

---

## 2. Files Modified & Created

### Modified
- `agents/agent0_router.py` — Added `modification_position`, `comparator`, and `structure_resolution_status` (`resolved` vs `unresolved_underspecified`).
- `agents/retrieval/source_record.py` — Added 5-level `relevance_category` field on `SourceRecord`.
- `agents/retrieval/dailymed_connector.py` — Filtered out false-positive negated titles (`"NON-ASPIRIN"`).
- `agents/knowledge_graph.py` — Added verified relationships for `triflusal` (`fluorinated_analog_of -> aspirin`), `COX-2 -> prostaglandin synthesis -> anti-inflammatory activity`, and modification-aware `discover_fallback_queries`.
- `agents/knowledge_agent.py` — Implemented 5-level relevance classification (`EXACT_DIRECT_EVIDENCE`, `CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE`, `INDIRECT_MECHANISTIC_EVIDENCE`, `COMPOUND_MENTION_ONLY`, `IRRELEVANT_EVIDENCE`), tightened modification queries, fixed `_evaluate_coverage` so only `EXACT_DIRECT_EVIDENCE` satisfies direct coverage, and triggered KG fallback whenever `direct_evidence_found` is `False`.
- `agents/chemistry_pharmacology_agent.py` — Filtered out `IRRELEVANT_EVIDENCE` / `COMPOUND_MENTION_ONLY`, added deterministic hypothesis-to-claim and claim-to-source alignment checks, and added fail-closed `INSUFFICIENT_EVIDENCE` gap summary fallback.
- `agents/literature_verification_agent.py` — Added `UNRELATED_TO_HYPOTHESIS` rejection before querying PubMed, plus `original_hypothesis` and `relevant_records` tracking.
- `agents/judge_agent.py` — Enforced deterministic verdict consistency (`NOT_EVALUABLE` cannot pair with `APPROVED`; `INSUFFICIENT_EVIDENCE` cannot pair with `APPROVED`/`SUPPORTED`; missing `evidence_ids` forces `NEEDS_REVISION`/`NOT_EVALUABLE`), and injected `requested_endpoint` into the prompt.
- `agents/orchestrator.py` — Passed `relevance_category` in `evidence` dicts and `requested_endpoints` to `JudgeAgent.evaluate()`.
- `ui/structure_view.py` & `ui/report.py` — Added `Parent Compound Only` heading and `Unresolved Derivative Structure` warning banner when `structure_resolution_status == "unresolved_underspecified"`.

### Created
- `tests/test_scientific_validation_regression.py` — All 10 mandatory regression tests.
- `COSIN_SCIENTIFIC_VALIDATION_BUG_REPORT.md` — This report.

---

## 3. Automated Unit Test Results (Mocked / Deterministic)

Command: `.\.venv312\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v`

- **Result:** **77 tests ran, 77 passed (`OK`)** in `0.581s`.
- Includes all 10 new regression tests in `tests/test_scientific_validation_regression.py`:
  1. `test_01_irrelevant_search_results_never_satisfy_direct_coverage` — PASS
  2. `test_02_no_direct_evidence_triggers_kg_fallback` — PASS
  3. `test_03_indirect_graph_evidence_discovers_triflusal_and_cox_paths` — PASS
  4. `test_04_agent2_rejects_unrelated_source_records_and_offtopic_claims` — PASS
  5. `test_05_agent3_rejects_unrelated_claim_without_querying_pubmed` — PASS
  6. `test_06_agent4_forbids_not_evaluable_with_approved` — PASS
  7. `test_07_genuine_direct_evidence_hypothesis_succeeds` — PASS
  8. `test_08_contradictory_evidence_caps_evs_and_blocks_approval` — PASS
  9. `test_09_unspecified_modification_position_marks_structure_unresolved` — PASS
  10. `test_10_consecutive_runs_have_zero_cross_run_contamination` — PASS

---

## 4. Live End-to-End API & Model Results (Unmocked)

Query: `"Adding a fluorine group to aspirin improves anti-inflammatory activity."`
Audit JSON: `data/processed/runs/12af445d4d1149a8938331c54afb6a34.json`

- **Agent 0:** `intent_type="CHEMICAL_MODIFICATION"`, `parent_compound="aspirin"`, `proposed_modification="fluorine"`, `modification_position="unspecified"`, `comparator="aspirin"`, `structure_resolution_status="unresolved_underspecified"`.
- **Agent 1 (Live PubChem, DailyMed, PubMed, Europe PMC + NetworkX KG):**
  - `direct_evidence_found=False`, `sufficiency_status="PARTIAL"`, `graph_fallback_triggered=True`.
  - All 8 retrieved records passed downstream were properly tagged `INDIRECT_MECHANISTIC_EVIDENCE` (no *Verbascum sinaiticum* plant extract records).
- **Agent 2 & Agent 4 (Live Ollama `ChemLLM-7B` & `llama3.2:3b`):**
  - Final status: **`NEEDS_REVISION`** (never `APPROVED`), `EVS=0`, `ARS=0`.
  - Neither the fluorination hypothesis nor any unrelated plant-extract claim was approved.

---

## 5. Remaining Scientific Limitations

1. **ChemLLM Metadata Echoing Under Indirect-Only Context:** When no direct experimental paper exists and only indirect/regulatory records are supplied, `ChemLLM-7B` can occasionally echo a DailyMed SPL metadata sentence (`"FDA Structured Product Labeling entry for aspirin..."`), which Agent 4 then rejects as `NEEDS_REVISION` (`EVS=0, ARS=0`). Filtering pure SPL metadata stubs before Agent 2 is a straightforward future refinement.
2. **Underspecified Derivative Structures:** Because `"Adding a fluorine group to aspirin..."` does not specify a substitution position (e.g., 2-, 3-, 4-, 5-, or 6-fluoro), COSIN displays only the parent aspirin structure (PubChem CID `2244`) and explicitly flags the derivative structure as unresolved.
3. **Hypothesis Truth Status:** No direct experimental study comparing a specific mono-fluorinated aspirin derivative against aspirin on anti-inflammatory activity was retrieved; therefore, COSIN neither confirms nor refutes the fluorination hypothesis.
