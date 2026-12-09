# COSIN publication-readiness plan

## Current status

COSIN has a five-agent implementation with two workflows, run-scoped evidence contracts, local model integrations, provider adapters, deterministic RS/DS calculations, mandatory fail-closed audit checks, and a growing regression suite. These engineering properties do not establish scientific accuracy or novelty. The current 12-case research benchmark is an unreviewed query scaffold, not an expert-labelled dataset. No ablation results are available.

## Evidence required before a paper can report performance

1. Freeze a dataset version with domain-expert labels for workflow, entities, relevant sources, atomic claim validity, verification outcome, final decision, and abstention appropriateness.
2. Verify DOI/PMID/PMCID metadata and source passages for every gold citation. Keep candidate records separate from reviewed gold evidence.
3. Define annotation instructions, adjudication procedure, annotator qualifications, disagreement handling, and inter-rater agreement before scoring.
4. Create leakage-aware development/test splits by study/source, not only by query string. Pre-register outcome definitions and thresholds.
5. Complete per-agent metrics, end-to-end metrics, calibration/abstention analysis, confidence intervals, and appropriate paired statistical tests.
6. Run each supported ablation on the same fixed split and model configuration. Add a dense/hybrid retrieval arm only after implementation and baseline comparison.
7. Re-run evaluation from a clean environment and record OS/Python/dependency versions, provider date/status, model tags/digests, seeds, prompts, raw predictions, and audit IDs.
8. Have domain experts review failure cases, scientific claims, safety language, and any novelty claim. Report negative results and incomplete stages.

## Current executable infrastructure

- Dataset/annotation scaffold: `data/evaluation/cosin_research_benchmark_v1.json`.
- Metric implementations: `agents/evaluation_metrics.py`.
- Dry-run/live runner: `agents/run_research_benchmark.py`.
- Ablation matrix: `data/evaluation/cosin_ablation_matrix_v1.json`.
- A live run requires an explicit case or limit, creates a unique output folder, and preserves historical audits.

## Open research and engineering work

- Expert annotation and source-level gold evidence are not yet available.
- Paired significance tests, inter-rater agreement, calibration, cost/resource aggregation, and automated claim/citation metrics are not yet implemented.
- Dense embeddings, hybrid retrieval, and cross-encoder ranking are not implemented; their benefit must be measured before inclusion.
- Full end-to-end scientific adjudication cannot be expected when upstream evidence or model output fails validation. The system must preserve abstention in those cases.
- Any paper must separate implementation tests, live integration checks, retrieval benchmarks, and expert-judged scientific outcomes.
