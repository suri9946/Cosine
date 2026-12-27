# COSIN Final Architecture

This document records the finalized Workflow A/B architecture. Agent responsibilities remain fixed; handoffs are validated and scoped to the current research run.

```mermaid
flowchart TD
  Q[Researcher Query] --> UI[Streamlit: cosin_app.py]
  UI --> O[ResearchOrchestrator]
  O --> A0[Agent 0: Intent Routing and Entity Extraction]
  A0 --> R{Workflow A or Workflow B?}
  R -->|A| A1A[Agent 1: Efficient Factual Retrieval]
  A1A --> VA[Validate and Rank Factual Sources]
  VA --> RA[Factual Report with Citations]
  RA --> AUD[Audit JSON]
  R -->|B| A1B[Agent 1: Bounded retrieval and coverage]
  A1B --> C{Evidence gaps and budget left?}
  C -->|Yes| KG[Scoped follow-up searches and optional graph tools]
  C -->|No| MAP[Rank studies and map compounds per study]
  KG --> MAP
  MAP --> IDS[Record available identifiers and structure status]
  IDS --> EP[EvidencePackage]
  EP --> A2[Agent 2: Primary Scientific Summary]
  A2 --> A3[Agent 3: Independent Claim Verification]
  A3 --> A4[Agent 4: Comparative Scientific Assessment]
  EP --> A4
  A2 --> A4
  A4 --> S[Relevance Score and Decision Score]
  S --> RB[Final Workflow B Report]
  RB --> AUD
```

## Workflow responsibilities

- **Agent 0** routes the query deterministically and extracts entities before either retrieval path begins. Current orchestration does not run an Agent 0 LLM planner (`agent0_llm_planning: false` in experiment metadata). The Agent 1 ChemLLM tool loop is a separate component and must not be described as Agent 0 planning.
- **Workflow A** uses Agent 1 factual retrieval. For supported target and class questions it searches PubMed and Europe PMC with the extracted terms, checks PubChem and DailyMed, and displays up to two cited passages. A different ATC category alone cannot establish that a drug falls outside a requested family. Missing direct evidence yields `NEEDS_MORE_EVIDENCE` for these lookups. Agents 2 through 4 are skipped.
- **Workflow B Agent 1** uses a bounded tool loop to collect evidence for an investigation. If model calls fail or coverage has gaps, the controller can recover a scoped planned query and build searches from the requested compounds, targets, endpoints and context. The tool budget constrains follow-up searches. Graph tools and related studies are optional. Agent 1 prepares the evidence package and study-level compound links.
- **Agent 2** remains the primary scientific summary writer and supplies material claims.
- **Agent 3** independently searches literature to verify the original hypothesis and Agent 2's claims. It receives the original hypothesis, Agent 2 summary, and claims.
- **Agent 4** makes the final comparative scientific assessment. It receives the original hypothesis, Agent 1 EvidencePackage, Agent 2 summary and claims, and Agent 3 findings.

## Handoff and provenance rules

- Handoffs use validated contracts in `agents/contracts.py` and must carry the same `run_id` as the EvidencePackage.
- Agent 1 evidence IDs remain unchanged across retrieval, Agent 2 citations, Agent 3 review, Agent 4 assessment, and audit output. Agent 3 literature records use stable PMID, PMCID, DOI, or provider identifiers.
- Retrieved source records and literature findings include current-run provenance. Cross-run evidence references are rejected by handoff validation.
- Coverage is adequate only when direct evidence meets the compound, endpoint, and experimental-model criteria. A returned record or a later similar-work match alone does not establish adequate direct coverage.
- Study compound roles default to `mentioned`. `tested_together`, `tested_separately`, and `comparator` are assigned only when matching study text contains explicit role language. Chemical IDs and structures are resolved from PubChem; unresolved identities are displayed as unresolved rather than invented.
- Relevance Score (RS) and Decision Score (DS) are deterministic, auditable operational indicators. They are not probabilities of truth.
- Every new run audit is versioned as `cosin.research-run.v1` and includes the run-scoped Agent 0 plan, configured model identifiers and prompt-template versions, generation settings, experiment toggles, provider/source statuses, stage timings, and final decision.
- Audits distinguish the Judge's scientific verdict and administrative decision from the post-gate final execution status. `actual_answer_approved` requires an approved final status, a non-empty answer, and no stage errors. `abstained` records a final `ABSTAIN`, `PARTIAL`, or `NEEDS_MORE_EVIDENCE` status. `technical_execution_failure` records stage exceptions and attempted provider errors/timeouts independently of scientific abstention; provider availability remains in per-provider status fields.
- Ablation toggles are explicit and audited. Disabling Agent 3 prevents Agent 4 review; disabling counter-evidence marks verification partial and blocks approval; disabling KG fallback cannot change direct-evidence coverage.

## Evaluation and execution status

- `agents/evaluation_metrics.py` implements retrieval ranking metrics, classification metrics, false administrative approval, appropriate abstention recall, over-abstention, answer coverage, technical failure rate, and Wilson intervals. Every operational proportion records numerator and denominator; missing annotations return `NOT_EVALUABLE` rather than a synthetic negative.
- `data/evaluation/cosin_research_benchmark_v1.json` is a query and annotation scaffold. Its citation entries are candidate sources only; they are not gold relevance labels. It is not expert-reviewed.
- `agents.run_research_benchmark` validates the dataset and supports explicit live runs in unique output directories. It requires a case or limit for live execution. Observed answer coverage and technical failure rate are available without expert labels; gold-dependent metrics remain `NOT_EVALUABLE`.
- Ablation configurations are in `data/evaluation/cosin_ablation_matrix_v1.json`. `existing_cosin_architecture` is retained as a non-executable historical alias for `full_cosin`. Conditions that disable Agent 3 or counter-evidence explicitly exclude final approval/outcome comparisons because the fail-closed prerequisite changes the outcome by construction. The no-hybrid and Agent 0 planning variants are blocked because those components are not implemented.
- `agents.evaluate_agent1` uses the live `KnowledgeAgent.search()` interface or a fixed JSON evidence snapshot (`cosin.agent1-evidence-snapshot.v1`) for offline replay. The snapshot captures ranked evidence and assessment status. New reports and snapshots use unique paths; the historical `data/processed/agent1_evaluation.json` is not overwritten.
- No scientific accuracy results, expert agreement, or completed ablation results are claimed from these artifacts.

## Main implementation files

- `agents/orchestrator.py`: routing, workflow separation, contract handoffs, run audit.
- `agents/knowledge_agent.py`: direct retrieval, coverage gate, KG fallback, similar-work discovery, evidence and study-compound mapping.
- `agents/retrieval/source_record.py`: source, coverage, package, and study-compound data contracts.
- `agents/contracts.py`: Agent 3 and Agent 4 validated handoffs.
- `agents/chemistry_pharmacology_agent.py`: Agent 2 summary and material claims.
- `agents/literature_verification_agent.py`: Agent 3 independent literature search and claim findings.
- `agents/judge_agent.py`: Agent 4 review, safeguards, RS and DS.
- `ui/report.py` and `ui/structure_view.py`: cited reports and query/study 2D structure displays.
