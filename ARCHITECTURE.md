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
  R -->|B| A1B[Agent 1: Direct-First Hypothesis Retrieval]
  A1B --> C{Adequate coverage?}
  C -->|No| KG[Knowledge Graph Fallback]
  C -->|Yes| SIM[Similar-Work Discovery]
  KG --> SIM
  SIM --> MAP[Rank Studies and Map Compounds per Study]
  MAP --> IDS[Resolve Verified Chemical IDs and 2D Structures]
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

- **Agent 0** routes the query immediately after intake and extracts entities before either retrieval path begins. The deterministic router is authoritative. Workflow B may use the configured `llama3.2:3b` to produce a strict Pydantic `ResearchPlan`; the model cannot change the route, explicit compounds, parent, proposed modification, or substitution position. Added retrieval concepts must be short verbatim phrases from the original query. Workflow A remains deterministic and makes no Ollama call.
- **Workflow A** uses Agent 1 factual retrieval, validates and ranks sources, and produces a cited factual report. It never invokes Agents 2, 3, or 4.
- **Workflow B Agent 1** retrieves direct hypothesis evidence first, assesses coverage, invokes KG fallback when direct coverage is inadequate, and always runs similar-work discovery after that decision. It prepares the evidence package and study-level compound links; it does not write the scientific summary.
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
- Ablation toggles are explicit and audited. Disabling Agent 3 prevents Agent 4 approval; disabling counter-evidence marks verification partial; disabling KG fallback cannot change direct-evidence coverage.

## Evaluation and execution status

- `agents/evaluation_metrics.py` implements retrieval ranking metrics, classification metrics, abstention/false-approval rates, and Wilson intervals. Missing annotations return `NOT_EVALUABLE` rather than a synthetic negative.
- `data/evaluation/cosin_research_benchmark_v1.json` is a query and annotation scaffold. Its citation entries are candidate sources only; they are not gold relevance labels. It is not expert-reviewed.
- `agents.run_research_benchmark` validates the dataset and supports explicit live runs in unique output directories. It requires a case or limit for live execution.
- Ablation configurations are in `data/evaluation/cosin_ablation_matrix_v1.json`. Agent 3, counter-evidence, KG fallback, Agent 0 planning, single-model interpretation, existing COSIN, and full COSIN variants are executable. The no-hybrid variant is blocked because dense/hybrid retrieval does not exist yet.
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
