# Ablation results status

**No comparative ablation study has been executed.** The feature flags and configurations are recorded in `data/evaluation/cosin_ablation_matrix_v1.json`. Two individual cases (Q001 and Q006) were run with `full_cosin` only as workflow smoke checks; they do not compare variants and are not scientific performance results.

The benchmark is unreviewed, so even live query runs produce predictions only and cannot support comparative performance claims. Use the same reviewed dataset version, split, provider/model configuration, and decision criteria across variants before calculating differences. Keep raw run audits and predictions in their unique experiment directory.

The no-hybrid-retrieval arm is not executable because dense/hybrid retrieval is not implemented. The no-Agent-3 variant correctly skips Agent 4 because the independent verification prerequisite is missing. The no-counter-evidence variant remains partial and cannot approve a claim.
