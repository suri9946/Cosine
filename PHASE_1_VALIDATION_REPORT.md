# Phase 1 validation report: evaluation integrity and reproducibility

## Scope and outcome

Phase 1 repository review and the requested evaluation-integrity repairs are complete. No model setting was changed, no benchmark labels or scores were fabricated, no historical experiment output was overwritten, and no live benchmark experiment was started. The current research scaffold remains unreviewed, so there are no new scientific accuracy or comparative ablation results.

## Current execution flow

The Streamlit UI (`cosin_app.py`, with shared presentation code under `ui/`) submits a query to `ResearchOrchestrator` in `agents/orchestrator.py`. Agent 0 (`agents/agent0_router.py`) deterministically routes the query and extracts user-grounded chemical/query fields. Current orchestration records `agent0_llm_planning: false`; the former Agent 0 planner is not implemented.

- **Workflow A:** Agent 1's `KnowledgeAgent` retrieves factual identity/label/source information from selected provider adapters (PubChem, DailyMed, and, for relevant safety/formulation cases, literature or FDA IID). The orchestrator formats a factual answer and skips Agents 2–4.
- **Workflow B:** Agent 1 uses the configured ChemLLM tool loop when present, or its deterministic provider-backed retrieval path when absent. It gathers direct hypothesis evidence, calculates direct coverage, may run Knowledge Graph fallback if coverage is insufficient, then performs related-work retrieval and prepares a run-scoped `EvidencePackage` with provenance.
- Agent 2 (`agents/chemistry_pharmacology_agent.py`) returns evidence-bound claims and a scientific summary. Agent 3 (`agents/literature_verification_agent.py`) independently searches PubMed/Europe PMC for the hypothesis, claims, and counter-evidence when enabled. Agent 4 (`agents/judge_agent.py`) calculates deterministic RS/DS and reviews claims/evidence against verification and audit prerequisites.
- The orchestrator applies fail-closed gates, stores stage timings/errors and the run audit under `data/processed/runs/` (or the selected experiment's `runs/` directory), and returns the final execution status. `agents/run_research_benchmark.py` validates the dataset and ablation, then writes live runs to new unique experiment directories. Its default is a no-write dry run.

## Issues discovered and root causes

1. **Agent 1 evaluator referenced a nonexistent BM25 field.** `KnowledgeAgent` is now a live/provider-backed retrieval orchestrator. It has no `bm25`; `load_documents()` is a no-op retained for compatibility. The same obsolete attribute check was present in `agents/evaluate_system.py`.
2. **The old retrieval evaluator assumed a local corpus schema.** It expected `source_path`, page, keyword/semantic scores, and local corpus content, while current `KnowledgeAgent.search()` returns ranked provider-backed evidence with source IDs, URLs, sections, and evidence metadata. The old historical report therefore cannot be reproduced by invoking the current retrieval API. Metric names and meanings were retained; missing source/page evidence is not silently inferred from URLs.
3. **Scientific and administrative outcomes were conflated.** The benchmark scorer fell back from a missing scientific verdict to an administrative decision and then to execution status. The orchestrator also replaced an approved Judge decision with `NEEDS_MORE_EVIDENCE` after a technical failure, then stored that replacement as the administrative decision.
4. **Operational metrics had ambiguous or implicit denominators.** The metric module did not distinguish answer coverage, technical failures, appropriate abstention recall, and over-abstention. Missing label families were not represented independently.
5. **The ablation manifest contained a duplicate condition and confounded comparisons.** `existing_cosin_architecture` and `full_cosin` had identical implemented flags. Disabled Agent 3/counter-evidence conditions trigger prerequisite gates that force abstention or block Judge approval, which can make final-decision comparisons misleading. README/model/schema documentation described unavailable Agent 0 planning or unbounded Agent 2 generation; the complete project blueprint described hybrid retrieval as a capability despite it not being implemented.
6. **Reproducibility records were incomplete.** The benchmark runner omitted dependency/runtime/hardware details, complete raw answer/error fields, and available local Ollama digests. It did not identify a dirty worktree or code snapshot checksum.

## Changes implemented

- Repaired Agent 1 retrieval evaluation to call `KnowledgeAgent.search()` without accessing `bm25` or invoking the no-op loader. Added `cosin.agent1-evidence-snapshot.v1` snapshots with ranked evidence, assessment status, direct-candidate count when exposed, provider status/timings, and adapter errors. Missing direct-candidate counts stay null. Replay validates benchmark identity/case coverage and runs offline. New reports and snapshots use unique output paths; the historical `data/processed/agent1_evaluation.json` remains separate.
- Removed the obsolete BM25 check from the system retrieval evaluator and made it write unique output files so a new run cannot replace its historical report.
- Added separate prediction/audit fields for scientific verdict, administrative decision, final execution status, actual answer approval, abstention, and technical execution failure. Approval requires an approved final execution status, a non-empty answer, and no recorded stage errors. The original Judge administrative decision is preserved when a later gate changes final status.
- Corrected benchmark scoring so scientific verdict classification reads only scientific-verdict labels and predictions; it never falls back to administrative decision or execution status. The legacy `expected_final_outcome` alias remains accepted, and documentation marks older fallback-based scores as non-comparable.
- Added metrics for false administrative approval, appropriate abstention recall, over-abstention, answer coverage, and technical failure rate. Metrics include numerators, denominators, and denominator definitions. False administrative approval excludes gold `NOT_EVALUABLE` cases. Coverage and technical failure are descriptive run metrics and remain reportable without expert labels.
- Added scientific/admin/execution/answer-approval/abstention/unavailable-verification regression cases, including the `SUPPORTED` + `NEEDS_MORE_EVIDENCE` case and missing label families.
- Marked `existing_cosin_architecture` as a non-executable historical alias of `full_cosin`. Documented comparison scope and approval eligibility for prerequisite-disabling variants. Dense/hybrid retrieval and Agent 0 LLM planning remain blocked as unimplemented.
- Expanded benchmark reproducibility records with commit and worktree status, source snapshot checksum, Python/platform, installed and declared dependencies, model identifiers and available Ollama tag digests, seeds, dataset checksum, experiment config, prompt versions, provider availability, hardware descriptors, execution time, raw answer/predictions, and stage error details.
- Updated evaluation, architecture, benchmark, ablation, dataset, reproducibility, model card, data schema, historical implementation-log/checklist context, limitations, README implementation details, and publication-readiness documentation. The long-form project blueprint is labeled as a historical blueprint where it describes unimplemented retrieval/planning components.

## Files modified

- Code: `agents/evaluate_agent1.py`, `agents/evaluate_system.py`, `agents/evaluation_metrics.py`, `agents/orchestrator.py`, `agents/run_research_benchmark.py`.
- Tests: `tests/test_evaluate_agent1.py` (new), `tests/test_evaluation_metrics.py`, `tests/test_orchestrator.py`, `tests/test_run_research_benchmark.py`.
- Configuration: `data/evaluation/cosin_ablation_matrix_v1.json`.
- Documentation: `README.md`, `ARCHITECTURE.md`, `EVALUATION_METHODOLOGY.md`, `BENCHMARK_RESULTS.md`, `ABLATION_RESULTS.md`, `REPRODUCIBILITY.md`, `PUBLICATION_READINESS_PLAN.md`, `DATASET_CARD.md`, `DATA_INVENTORY.md`, `LIMITATIONS.md`, `DATA_SCHEMA.md`, `MODEL_CARD.md`, `COSIN_IMPLEMENTATION_CHECKLIST.md`, `IMPLEMENTATION_LOG.md`, `complete_project_info.md`.
- This report: `PHASE_1_VALIDATION_REPORT.md`.

Pre-existing untracked run records and experiment directories were present before this work. They were left intact. No files under the historical `data/processed/agent1_evaluation.json` result or preserved run records were edited by these changes.

## Tests and checks executed

- Full discovered unit suite: `.\.venv312\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v` — **295 tests passed**, 0 failed/errors. The previously reported baseline was 284 passing tests; eleven regression tests were added. Tests verify software behavior only and do not establish scientific accuracy.
- Research benchmark dry run: `python -m agents.run_research_benchmark --case-id Q006` — passed; dataset checksum and selected config reported; no provider calls or output files written.
- Agent 1 evaluator CLI help: `python -m agents.evaluate_agent1 --help` — passed.
- JSON parsing for the research benchmark and ablation matrix — passed.
- `git diff --check` — passed.

`tests/live_e2e_check.py` is a separate manual live integration script that contacts local Ollama and external providers. It was not run; it is not included by the discovered `test_*.py` suite, and Phase 1 explicitly does not start live experiments.

## Remaining limitations

- All 12 research benchmark cases remain unreviewed. No gold scientific verdicts, administrative decisions, appropriate-abstention labels, or expert source-relevance labels exist. Gold-dependent research metrics are therefore `NOT_EVALUABLE`.
- The historical Agent 1 score is from a former local-corpus evaluation. Current live provider retrieval has a different evidence schema and is not a comparable rerun. Fixed snapshots enable repeatable offline replay of captured retrieval evidence, but do not make the scientific labels valid.
- External provider content/availability can change. The research benchmark records provider state per case; it does not freeze all providers. The new snapshot facility is for the Agent 1 retrieval evaluator.
- GPU detection is not implemented and is marked `NOT_QUERIED`. Local model digests are recorded when Ollama's tag API returns them; unavailable digests remain null. A dirty worktree is flagged and a source checksum is included.
- Paired significance tests, inter-rater agreement, calibration, cost/resource accounting, and leakage-aware train/development/test splits remain future work.
- The test suite does not establish clinical utility, scientific accuracy, publication readiness, or novelty.

## Tasks requiring human domain expertise

- Independently validate the paracetamol expected-term/source/page labels and decide whether they remain appropriate for the current Agent 1 evidence schema.
- Write annotation guidance and have qualified domain experts review benchmark queries, atomic claims, evidence passages, scientific verdicts, administrative decisions, final execution expectations, and abstention appropriateness.
- Verify each gold source and passage, adjudicate disagreements, record annotator qualifications, and report inter-rater agreement before performance claims.
- Predefine clinically/scientifically appropriate approval and abstention policy, dataset splits, evaluation thresholds, and statistical analysis before any large-scale experiment.
- Domain experts must assess scientific/clinical limitations and interpret any future errors or positive results. Software tests cannot substitute for that review.
