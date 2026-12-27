# Ablation results status

**No comparative ablation study has been executed.** The feature flags and configurations are recorded in `data/evaluation/cosin_ablation_matrix_v1.json`. Two individual cases (Q001 and Q006) were run with `full_cosin` only as workflow smoke checks; they do not compare variants and are not scientific performance results.

The benchmark is unreviewed, so even live query runs produce predictions only and cannot support comparative performance claims. Use the same reviewed dataset version, split, provider/model configuration, and decision criteria across variants before calculating differences. Keep raw run audits and predictions in their unique experiment directory.

The no-hybrid-retrieval and Agent 0 LLM-planning arms are blocked because those components are not implemented. `existing_cosin_architecture` has the same implemented flags as `full_cosin`; it is retained as a historical alias and is now non-executable to prevent duplicate-condition comparisons.

The single-model interpretation baseline, no-Agent-3, and no-counter-evidence conditions remain executable for scoped diagnostics. They disable approval prerequisites, so their automatic abstention/blocked decisions are not eligible for final-approval or final-outcome comparisons. Their manifest entries restrict comparison scope to routing, retrieval, Agent 2 claims, or verification coverage. The no-KG-fallback condition changes a currently implemented retrieval behavior and can be compared when the dataset, evidence inputs, provider state, and model settings are held constant.
