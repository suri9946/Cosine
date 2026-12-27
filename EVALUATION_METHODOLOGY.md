# Evaluation methodology

## Agent 1 retrieval slice

`data/evaluation/paracetamol_agent1_benchmark.json` defines ten fixed questions with expected terms, source paths, page anchors, and answer-present flags. `agents/evaluate_agent1.py` calls the current `KnowledgeAgent.search()` API (live retrieval) or replays a fixed evidence snapshot. It does not depend on a BM25 index; `KnowledgeAgent.load_documents()` is a retained no-op compatibility method.

Live retrieval can change as providers and their records change. A snapshot created by the evaluator stores the complete returned evidence objects, Agent 1 assessment status, and direct-candidate count under schema `cosin.agent1-evidence-snapshot.v1`. Replay requires the exact benchmark ID and case set and makes no provider calls. The snapshot SHA-256 and benchmark SHA-256 are recorded in the evaluation report. The live CLI writes unique report and snapshot paths beneath `data/processed/evaluations/agent1/`; it does not overwrite `data/processed/agent1_evaluation.json`.

Metric meanings are retained from the previous report:

- `present_case_relevance_at_5`: fraction of answer-present cases with at least one expected term in the returned top five; denominator is all answer-present cases.
- `expected_source_recall_at_5`: fraction of answer-present cases whose expected source path occurs in top five; denominator is all answer-present cases.
- `gold_source_page_recall_at_5`: fraction of answer-present cases with an expected page whose expected source and page occur in top five; denominator is cases with an expected page.
- `traceability_rate`: fraction of all cases where every returned item has source ID, source path, evidence ID, and page or section; denominator is all cases. An empty result list is vacuously complete under this historical definition.
- `absent_cases_marked_insufficient`: fraction of answer-absent cases assessed as insufficient; denominator is all answer-absent cases.
- `absent_cases_with_direct_candidates`: count of answer-absent cases with at least one direct candidate.

The current `KnowledgeAgent.assess_evidence()` does not expose a direct-candidate count. For live runs the evaluator therefore records that metric as `null` when the count is unavailable, and snapshots preserve that null rather than treating absence as zero. `absent_cases_with_direct_candidates_known_denominator` records how many absent cases supplied an explicit count.

Metrics with an empty denominator are `null`, and each denominator is emitted alongside its metric. These are retrieval/traceability checks, not scientific accuracy, clinical safety, or expert judgments. The existing `data/processed/agent1_evaluation.json` is a historical result from the former local-corpus evaluator and remains separate from new runs. Its reported scores must not be interpreted as results from current live Agent 1 retrieval. `agents.evaluate_system` also writes unique new reports, preserving its historical `data/processed/system_retrieval_evaluation.json` output.

## Scientific and administrative outcome evaluation

The research benchmark is `data/evaluation/cosin_research_benchmark_v1.json`, a 12-case unreviewed scaffold. Candidate citations are not gold evidence. No scientific outcome score is available until qualified experts provide documented annotations.

Predictions and annotations distinguish these fields:

1. **Scientific verdict**: the evidence judgment (for example `SUPPORTED`, `CONTRADICTED`, `INSUFFICIENT_EVIDENCE`, `NOT_EVALUABLE`, or `VERIFICATION_UNAVAILABLE`). It is scored only against `expected_scientific_verdict`. The legacy `expected_final_outcome` remains accepted as a deprecated alias for this metric so existing annotations remain usable; because earlier predictions could fall back to administrative or execution status, scores from that older mixed implementation are not directly comparable.
2. **Administrative decision**: Judge disposition such as `APPROVED`, `APPROVED_WITH_LIMITATIONS`, `NEEDS_MORE_EVIDENCE`, or `ABSTAIN`. Scored only against `expected_administrative_decision`.
3. **Final execution status**: status after fail-closed gates and technical execution (`COMPLETED`, approved statuses, `NEEDS_MORE_EVIDENCE`, `ABSTAIN`, or `PARTIAL`). Scored only against `expected_final_execution_status`.
4. **Actual answer approval**: true only when the final status is approved, a non-empty answer exists, and no stage error occurred. Scored against `expected_answer_approved`.
5. **Abstention**: `abstained` is true when final execution status is `ABSTAIN`, `PARTIAL`, or `NEEDS_MORE_EVIDENCE`. Appropriateness is labeled by `expected_abstention_appropriate`.
6. **Technical execution failure**: `technical_execution_failure` is true when the run records one or more stage errors or an attempted provider operation reports `ERROR`, `TIMEOUT`, or `FAILED` (including nested Agent 3 provider errors). Provider availability is retained separately in per-provider status records. An empty/no-match response is not a technical failure. Technical failure can coexist with a safe scientific abstention.

Metrics and denominators are:

- Scientific verdict classification: accuracy and per-class/macro metrics among cases with expert scientific verdict labels.
- False administrative approval rate: predictions approved (`APPROVED` or `APPROVED_WITH_LIMITATIONS`) divided by gold cases with an explicit non-approved administrative disposition. `NOT_EVALUABLE` is excluded from this denominator.
- Appropriate abstention recall: gold-appropriate abstentions predicted as abstained divided by cases labeled `expected_abstention_appropriate=true`.
- Over-abstention rate: predicted abstentions among cases labeled `expected_abstention_appropriate=false`, divided by those gold answerable cases.
- Answer coverage: selected attempts with a non-empty answer divided by all selected execution attempts.
- Technical failure rate: selected attempts with at least one recorded stage error or attempted provider technical failure divided by all selected execution attempts.

Every binary metric reports numerator, denominator, and denominator definition. A missing gold label family yields `NOT_EVALUABLE`; it is not inferred from another outcome field. Technical failure rate and answer coverage describe observed run behavior even when expert labels are absent. The legacy top-level `final_outcome` field is a deprecated alias of scientific-verdict classification in this implementation; its prior fallback-based scores are not comparable. Unit tests establish software behavior only and do not establish scientific accuracy.

## Existing research benchmark runner

`agents/run_research_benchmark.py` validates annotation status, requires an explicit case or limit before live execution, and creates a unique experiment directory. It records predictions, run audit files, config, commit and runtime metadata, declared/installed dependencies, model identifiers and digest availability, random seed, dataset checksum, prompt versions, provider status, hardware descriptors, elapsed time, raw outputs, and error details. Model digests and GPU details are explicitly marked unavailable when not queried. Provider snapshots are not frozen by the runner; use fixed evidence snapshots for offline Agent 1 evaluation.

## Agent 2, Agent 3, and Agent 4 research measures

Agent 2/3/4 scientific quality requires expert-labeled claims, source passages, support/contradiction decisions, and adjudication. Include contradictory and insufficient-evidence cases; report citation traceability, evidence coverage, conflict preservation, calibration/abstention behavior, and domain-reviewed failures. RS and DS are deterministic operational scores, not probabilities of truth.

## Ablations

`data/evaluation/cosin_ablation_matrix_v1.json` declares the experiment toggles and comparison scope. `existing_cosin_architecture` is a non-executable historical alias for `full_cosin`, as their implemented flags are identical. Disabled Agent 3 and counter-evidence conditions cause prerequisite gates to block Judge approval; they may be compared on upstream behavior or verification coverage, but not as unbiased final-approval/outcome ablations. Dense/hybrid retrieval and Agent 0 LLM planning remain unimplemented and blocked. No comparative ablation experiment has been run.

## Outstanding evaluation work

Gold labels need expert source verification, annotation instructions, qualification records, adjudication, disagreement reporting, and leakage-aware splits. Paired significance testing, inter-rater agreement, calibration, latency/cost aggregation, and fully automatic claim/citation scoring are not implemented. No large-scale live experiment is part of Phase 1.
