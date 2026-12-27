# COSIN implementation log

> Historical implementation entries below retain the state and test counts at the time they were written. For the current evaluation-integrity and reproducibility state, use `PHASE_1_VALIDATION_REPORT.md` (295 tests passed); Agent 0 LLM planning is not active in current code.

## 2026-12-09 — Master engineering directive

### Baseline and protections

- Read the supplied engineering directive and inspected the repository's router, agents, contracts, orchestrator, evaluation data, report UI, environment template, and tests.
- Initial test baseline: `python -m unittest discover -s tests -p 'test_*.py'` — **121 tests passed** before this set of edits.
- `.env` was not opened or modified. Existing untracked run/audit files were preserved. New benchmark executions use unique output directories.
- Both configured Ollama models were available and returned schema-constrained JSON in a short live integration check. This verifies availability/format handling only, not scientific reasoning quality.

### Implemented in this phase

- Added strict Pydantic v2 Agent 0 plan validation, exact configured model names, and a deterministic fallback. Workflow A remains model-free. Workflow B plan output cannot change route/identity/modification fields; planner phrases must be query-grounded. The plan and generation/prompt configuration are stored in the run audit.
- Connected short grounded planner concepts to Agent 1 related-work search only. Direct-evidence coverage continues to use the deterministic extraction/coverage path.
- Added explicit ablation controls for Agent 3, counter-evidence search, KG fallback, Agent 0 planning, and Agent 4. Skipping Agent 3 also skips Agent 4; disabling counter-search leaves verification partial and blocks approval.
- Added a versioned run-audit schema marker and model/prompt/experiment configuration metadata.
- Added a versioned unreviewed benchmark scaffold, candidate-only citation references from a preserved run, retrieval/classification/abstention metrics with Wilson intervals, and a dry-run/live benchmark runner that creates unique result directories.
- Added an ablation matrix. Dense/hybrid retrieval is accurately marked unavailable because that component is not implemented.
- Wired the ablation matrix's shared seed into Ollama sampler options for Agent 0, Agent 2, and Agent 4, and record it in each run's experiment configuration. This controls model sampling only; it does not freeze provider data or guarantee bit-for-bit reproducibility across builds/hardware.
- Updated the Streamlit report to show the validated plan, model/experiment configuration, and KG fallback status.
- Rewrote the stale README and updated architecture, data schema/inventory, and evaluation methodology; added publication-readiness and limitation/status planning docs.

### Validation status

Focused regression tests passed after these edits: planner validation/fallback, run-scoped audit serialization, Agent 1 related-query behavior, KG ablation, counter-evidence ablation, evaluation metric behavior, and benchmark dry-run validation. The full test suite and representative live Workflow A/B checks are recorded below after completion.

### Remaining known gaps

- The new research benchmark is unreviewed; scientific accuracy metrics are not currently estimable.
- The evaluation runner computes available routing/entity/retrieval/final-outcome/abstention metrics when explicitly expert-reviewed labels are supplied. The current dataset has no such labels, so those metrics remain `NOT_EVALUABLE`.
- Paired significance tests, inter-rater agreement, calibration, cost/resource metrics, and fully automated claim/citation scoring remain unimplemented.
- Dense/hybrid retrieval and reranking are not implemented or measured.
- A live run can still abstain when providers or model output produce no admissible evidence/claims. Such a result must not be relabelled as success.

### Final validation and live checks

- Complete automated suite after all edits: `.\.venv312\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py'` — **145 tests passed**. This includes annotation-integrity, expert-label metric, nested JSON serialization, and sampler-seed regressions.
- Benchmark dry run validated all 12 cases, returned `all_labels_expert_reviewed: false`, and wrote no results.
- Workflow A live smoke case Q001 completed as `NEEDS_MORE_EVIDENCE`; PubChem and DailyMed were `ERROR` through the configured proxy. The workflow correctly had no Agent 2/3/4 outputs. Run ID: `761b1680852b413b972cb5c2baa23620`.
- Workflow B live smoke case Q006 completed as `ABSTAIN` / `NOT_EVALUABLE`; PubChem, DailyMed, PubMed, and Europe PMC were `ERROR` through the configured proxy. Agent 3 attempted the hypothesis-only search path; Agent 4 was skipped because required validated evidence/claims were absent. Run ID: `061666d06d3f4c00a516ed9ceed57692`.
- Smoke run artifacts are isolated under `data/processed/evaluations/cosin-research-benchmark-v1_full_cosin_20261209T163735Z_926f1a87/` and `..._20261209T163747Z_9e003d6d/`. They are predictions/audits only and carry no benchmark metrics.
- The earlier local Ollama checks, and a final check with seed `20261209`, confirmed both configured model tags answered a schema-constrained JSON request. The latest live Workflow B smoke did not reach ChemLLM because retrieval produced no eligible passages; this does not validate live scientific claim generation.
- The benchmark runner now serializes nested Agent 3/4 dataclasses as JSON data (no `repr` fallback) and blocks metrics from unreviewed labels. Metric implementations cover available routing, entity, retrieval, final-outcome and abstention annotations only. The current 12-case scaffold remains unreviewed.

### Current completion boundary

The code paths and regression contracts are implemented for the existing architecture, including deterministic scoring and approval blockers. End-to-end scientific adjudication is not live-verified in the current provider environment. Dense/hybrid retrieval, expert-annotated labels, comprehensive claim/citation evaluation, paired statistics, calibration, inter-rater agreement, and cost/resource analysis remain incomplete. No performance or publication-readiness claim is made.
