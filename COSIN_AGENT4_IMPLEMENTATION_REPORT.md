# COSIN Agent 4 Scientific Validation Upgrade — Implementation Report

**Status:** Implemented after explicit `PROCEED` approval on 2026-12-07
**Verification date:** 2026-12-08
**Scope:** Agent 4 adjudication and directly related Agent 2/3 orchestration, evidence provenance, audit, and Streamlit status reporting

## Implemented changes

- Agent 3 now searches the exact researcher hypothesis, each Agent 2 claim, and counter-evidence as separate paths. The paths retain their query history, provider status/errors, evidence IDs, run identity, and provenance. The hypothesis/counter paths continue when Agent 1 has no records or Agent 2 fails.
- Agent 4 validates claim and evidence identity against a canonical run-scoped registry, returns source relations and scientific outcomes separately from administrative decisions, and abstains on invalid model output.
- DS distinguishes `PARTIALLY_SUPPORTED` from `MIXED_EVIDENCE`. Partial support contributes 0.5 to the numerator; unresolved mixed claims are counted separately, excluded from the numerical denominator, and block approval.
- RS components now carry IDs, rationale, and assessment status. Python validates component records and calculates the weighted aggregate using the versioned `agent4_alignment_v1` method. Incomplete assessments are `PARTIAL`; missing values are not converted to zero.
- A mandatory seven-item scientific evidence audit checks compound identity, actual modification/combination, endpoint, model/species, study type, measured outcomes, and whether Agent 2 overstates the original study. Applicable checks require study evidence IDs and a rationale; incomplete/failed checks block approval.
- ResearchOrchestrator records Agent 2 failures in execution-path and stage-error records, runs independent Agent 3 paths where possible, and explicitly marks downstream states. The tracker renders error details from callback payloads. The report displays separate paths, outcomes, scoring, audit, coverage, verdict, and administrative decision while preserving legacy fields.

## Files changed

- Application: `agents/chemistry_pharmacology_agent.py`, `agents/contracts.py`, `agents/judge_agent.py`, `agents/literature_verification_agent.py`, `agents/orchestrator.py`, `agents/retrieval/source_record.py`, `ui/report.py`, `ui/tracker.py`
- Tests: `tests/test_cosin_frontend.py`, `tests/test_judge_agent.py`, `tests/test_literature_verification_agent.py`, `tests/test_orchestrator.py`, `tests/test_scientific_validation_regression.py`, `tests/test_source_record.py`
- Documentation: `README.md`, `COSIN_AGENT4_DIAGNOSTIC_REPORT.md`, `COSIN_AGENT4_UPGRADE_PLAN.md`, and this report

`cosin_app.py`, model names, dependencies, connectors, Agent 0 routing, knowledge graph seeds, and Streamlit layout were not changed.

## Verification results

- Python compilation: 22 files under `agents/` and `ui/` compiled successfully with the project Python 3.12 interpreter.
- Complete automated suite: **84 passed**. The suite covered Judge scoring and audit gates, Agent 3 search-path separation, run-scoped evidence contracts, orchestration outcomes, frontend error rendering, and historical audit compatibility.
- Mocked Workflow B integration: completed with the three separate Agent 3 paths and an additive persisted audit record. Agent 2 failure, provider failures, and missing evidence remain distinguishable from scientific contradiction.
- Streamlit UI startup: the edited app started on temporary port 8502. The new-research screen and all five stage rows rendered, including the updated Agent 4 stage description. The temporary server and browser tab were closed. The pre-existing port-8501 server was left untouched.
- `git diff --check`: passed after the final documentation update.
- Existing saved audit files `4b4bd65ea36a481ba39d43e23a02685a.json` and `bae63d9ea6e94d79bb310a6ac93180fd.json` were preserved. Test-generated JSON records were removed after inspection.

## Live model and operational results

- Local Ollama exposed the configured ChemLLM and Llama 3.2 models. A live full-flow smoke produced an Agent 2 claim and completed the independent literature step. The first Judge response contained duplicate/unknown RS component IDs and was rejected.
- The Judge prompt was then updated to enumerate the exact required RS and audit IDs and generation capacity was raised. A Judge-only live retry still returned an incomplete `compound_identity` audit item without evidence IDs. The system safely returned `NEEDS_MORE_EVIDENCE` / `INSUFFICIENT_EVIDENCE`; it did not fabricate a score, study finding, or approval. This local model-contract limitation remains visible and fail-closed.
- The screenshot's port-8501 page was the earlier saved ibuprofen run: it displayed five sources together with the old contradictory no-evidence caption and old EVS/ARS report text. A fresh edited app instance on port 8502 rendered the revised UI. The existing port-8501 process was not interrupted or used for a fresh submission.
- PubChem and DailyMed DNS errors are external network-resolution failures. The implementation preserves provider-specific availability and continues with other usable sources; it cannot repair host DNS. The 182-second Stage 2 error in the historical saved audit is recorded only as `OllamaUnavailable`, so its precise timeout-versus-connection cause cannot be recovered.

## Limits

Automated tests and the live smoke verify software behavior and contract enforcement; they do not validate scientific truth or clinical safety. The live Judge's incomplete audit output means that this configured local model may abstain on real questions until it can satisfy the complete evidence-linked output contract. Remote-provider behavior still depends on the machine's DNS/network access.
