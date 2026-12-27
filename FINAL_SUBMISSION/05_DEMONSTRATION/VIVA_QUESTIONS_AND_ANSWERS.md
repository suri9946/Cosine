# VIVA Questions and Answers

## 1. Why multiple agents?

The stages separate retrieval, interpretation, independent checking and final review. This can improve traceability, but extra stages add latency and can still fail.

## 2. Why ChemLLM?

It is the configured local chemistry-oriented model in this project. The current records do not establish it is more accurate than another model.

## 3. Why a knowledge graph?

The existing KG fallback represents entity relationships and can guide retrieval. It is an implemented fallback, not a validated source of scientific truth.

## 4. Why deterministic scoring?

Deterministic rules make parts of evidence matching and administrative checks replayable. They are not a calibrated scientific accuracy score.

## 5. What if an LLM hallucinates?

Claims must link to retrieved evidence and pass checks; invalid output is rejected, and the system can abstain. These controls reduce risk but cannot guarantee zero hallucinations.

## 6. How is evidence verified?

Agent 3 searches independently, while Agent 4 checks claim/source relationships and the administrative gate. Citation existence alone does not prove entailment.

## 7. How are contradictory studies handled?

Counter-evidence searches and evidence relations can expose disagreement. A direct contradiction still needs an eligible source and proposition; nonsignificance is not automatically contradiction.

## 8. What happens if the internet fails?

Provider errors are recorded. Saved experiment replay works offline, while new live research may return incomplete evidence or abstain.

## 9. Why is accuracy unavailable?

There are no independently expert-reviewed labels for the development cases, so scientific accuracy and related metrics are NOT_EVALUABLE.

## 10. What is the difference between RS and accuracy?

RS is an operational evidence-alignment score. Accuracy measures correctness against a suitable reference. RS is not accuracy.

## 11. How is COSIN different from basic RAG?

COSIN has separate retrieval, interpretation, independent literature verification, counter-evidence and judge stages. A matched experiment is still needed to establish comparative benefit.

## 12. What are the actual research contributions?

The current contribution is an implemented and auditable system design with conservative evidence and failure handling. Novelty and scientific superiority have not been established here.

## 13. What is the computational complexity?

It depends on retrieval corpus sizes, provider queries and model generation. End-to-end latency is measured empirically; no formal complexity benchmark is included.

## 14. What are evaluation limitations?

Development-only questions, no expert labels, unmeasured baseline runs, changing snapshots and missing resource telemetry limit inference.

## 15. Can Q003 be called correctly abstained?

The system abstained because no eligible claim was generated. This is operationally appropriate under the gate, but an expert label is needed to score scientific abstention quality.

## 16. What does citation traceability mean?

A returned citation ID or URL maps to a retrieved record. Traceability does not establish that the record supports the claim.

## 17. Why can the judge be skipped?

When Agent 2 cannot produce a valid evidence-linked claim, Agent 4 has no claim to adjudicate. Skipping avoids a verdict unsupported by a valid claim.

## 18. What is a source-record agreement check?

It compares an objective answer field with a separately stored structured value from the run. It measures agreement with that record, not independent truth or general scientific accuracy.

## 19. Why are B1/B2 not shown as scores?

No saved matched runs exist for those variants. They are implemented but unmeasured, so no estimates are shown.

## 20. Did the model change between historical runs?

The saved configurations identify the configured model IDs. Prompt versions and execution configurations changed; the run-level manifest should be checked for each comparison.

## 21. Did the speedup prove an optimization worked?

No. Historical timings are observations from separate executions with different source snapshots and potentially different provider conditions; they do not prove causality.

## 22. How does the system handle empty model output?

The structured-output parser rejects invalid or empty content according to the task contract; errors remain visible and downstream stages can be skipped.

## 23. How does it handle missing labels?

Scientific metrics return NOT_EVALUABLE rather than inserting zero or treating AI output as ground truth.

## 24. What does fallback mean?

Fallback is deterministic retrieval/action logic used after a model action fails or cannot proceed. It must be recorded separately from successful model actions.

## 25. How can the demo run without Wi-Fi?

Use Saved Experiment Replay and open the standalone dashboard generated from saved artifacts. It is labelled historical and is not a fresh live run.
