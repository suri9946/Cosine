# COSIN limitations and incomplete work

- The research benchmark is a 12-query scaffold with no expert annotations. Scientific decision accuracy, false-approval rate against expert labels, inter-rater agreement, and confidence calibration are unknown.
- The current corpus inventory remains paracetamol-focused; live APIs expand available records but are not a substitute for a curated gold corpus.
- Retrieval supplies candidate records and often only abstracts/metadata. A record, title, or compound mention alone does not validate a scientific claim.
- Agent 0 extraction remains constrained by the deterministic router. The LLM plan is restricted to user-grounded phrases and cannot override chemical identity/modification fields; broad entity recognition may therefore be incomplete.
- There is no dense/hybrid retrieval, embedding evaluation, or reranker. The no-hybrid ablation is blocked until such a component exists.
- Paired significance tests, inter-rater agreement, calibration metrics, cost/resource accounting, and full automatic claim/citation scoring are not implemented.
- Local Ollama availability and a schema-constrained JSON response do not demonstrate scientific reasoning quality. Models have finite context windows, and invalid model responses can lead to abstention.
- External provider status can change, and rate limits/network access can affect latency and coverage. Provider failure is not evidence of scientific absence.
- The system is an evidence-analysis aid, not clinical advice or a validated medical decision tool.
