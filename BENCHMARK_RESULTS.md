# Benchmark results status

## COSIN research benchmark v1

**No expert-annotated benchmark metrics are available.** `data/evaluation/cosin_research_benchmark_v1.json` has 12 unreviewed cases and no gold labels. The live runner records observed answer coverage and technical-failure rate but leaves gold-dependent metrics `NOT_EVALUABLE`; it does not treat missing labels as errors or negative outcomes. Scientific verdict, administrative decision, final execution status, actual answer approval, abstention, and technical failure remain distinct fields.

### Live smoke executions (2026-12-09)

- Q001 factual lookup selected Workflow A and ended `NEEDS_MORE_EVIDENCE`; PubChem and DailyMed returned proxy errors. Agent 2/3/4 remained skipped as required. Run ID `761b1680852b413b972cb5c2baa23620`.
- Q006 chemical-modification hypothesis selected Workflow B and ended `ABSTAIN` / `NOT_EVALUABLE`; PubChem, DailyMed, PubMed, and Europe PMC returned proxy errors. Agent 3 attempted an independent hypothesis search; Agent 4 was skipped without validated evidence and claims. Run ID `061666d06d3f4c00a516ed9ceed57692`.
- Both runs were saved to unique experiment directories. These are integration smoke checks, not expert-labelled benchmark results, and no accuracy metrics are reported.

## Existing Agent 1 retrieval result

`data/processed/agent1_evaluation.json` is an earlier paracetamol-only local-corpus evaluation. Its expected-term/source/page and provenance figures are historical retrieval/traceability checks, not expert judgments of scientific correctness and not results from current live Agent 1 retrieval. The repaired evaluator writes new unique reports and evidence snapshots under `data/processed/evaluations/agent1/`; the historical file is preserved.

## Metric definitions and integrity

The repaired runner never substitutes administrative decision or final execution status for a missing scientific verdict. False administrative approval is conditioned on expert-labeled non-approved administrative decisions. Appropriate abstention recall and over-abstention use the explicit gold appropriateness label. Answer coverage and technical failure rate use all selected execution attempts. Each proportion stores its numerator and denominator. Missing gold fields remain `NOT_EVALUABLE`.

## Test results

Automated unit tests verify software behavior and contracts. They are not scientific benchmark results. The Phase 1 validation report records the actual suite result for this revision.
