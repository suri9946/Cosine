# Benchmark results status

## COSIN research benchmark v1

**No benchmark metrics are available.** `data/evaluation/cosin_research_benchmark_v1.json` has 12 unreviewed cases and no gold labels. The live runner records predictions and emits `NOT_COMPUTED_UNEXPERT_ANNOTATED_DATASET`; it does not treat missing labels as errors or negative outcomes. It can compute the currently implemented routing/entity/retrieval/final-outcome/abstention metrics only after valid expert annotations are added.

### Live smoke executions (2026-12-09)

- Q001 factual lookup selected Workflow A and ended `NEEDS_MORE_EVIDENCE`; PubChem and DailyMed returned proxy errors. Agent 2/3/4 remained skipped as required. Run ID `761b1680852b413b972cb5c2baa23620`.
- Q006 chemical-modification hypothesis selected Workflow B and ended `ABSTAIN` / `NOT_EVALUABLE`; PubChem, DailyMed, PubMed, and Europe PMC returned proxy errors. Agent 3 attempted an independent hypothesis search; Agent 4 was skipped without validated evidence and claims. Run ID `061666d06d3f4c00a516ed9ceed57692`.
- Both runs were saved to unique experiment directories. These are integration smoke checks, not expert-labelled benchmark results, and no accuracy metrics are reported.

## Existing Agent 1 retrieval result

`EVALUATION_METHODOLOGY.md` records an earlier paracetamol-only corpus evaluation with expected-term/source recall and provenance checks. Those machine-authored checks are retrieval/traceability measurements, not expert judgments of scientific correctness. They are historical and are not results from the new 12-case scaffold.

## Test results

Automated unit tests verify software behavior and contracts. They are not scientific benchmark results. The final test count for the current implementation is recorded in `IMPLEMENTATION_LOG.md` and `COSIN_IMPLEMENTATION_CHECKLIST.md` after the full run.
