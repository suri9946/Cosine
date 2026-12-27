# Technology comparison — COSIN vs. commercial scientific-research AI

**Prepared:** 2026-12-27 · **Sources accessed:** 2026-12-27
**COSIN facts in this document were read from the source tree at `.`**, not from marketing material. Competitor facts carry the `[OFFICIAL]` / `[SECONDARY]` / `[NOT DOCUMENTED]` markers defined in `COMPETITOR_PROFILES.md`.

---

## 1. Architecture

### COSIN (verified in source)

A five-stage pipeline with a fixed execution order, Agent 0 → 1 → 2 → 3 → 4, and two workflows (A: Agents 0–1, no LLM; B: all five).

| Stage | Implementation | Version string in run audits |
|---|---|---|
| Agent 0 — query understanding | **Fully deterministic.** No LLM, no network. Rule- and lexicon-based extraction into a validated Pydantic object (`cosin.research-query.v1`) with character spans tying every entity back to the original query text. | `agent0_deterministic_router_v6` |
| Agent 1 — evidence retrieval | ChemLLM-7B drives a **bounded tool-calling loop** over 13 typed tools; a deterministic Python controller gap-fills when the model stalls and decides sufficiency. | `agent1_tool_research_v6`, `agent1_tools_v2` |
| Agent 2 — interpretation | Same ChemLLM model, **no tools**, receives a frozen copy of the evidence package with Agent 1's plan and tool history stripped. | `COSIN_AGENT2_MAX_TOKENS` default 2048 |
| Agent 3 — verification | Independent PubMed + Europe PMC searches: original-hypothesis path, per-claim path, counter-evidence path; plus a deterministic re-check of the Agent 1 records each claim cites. | — |
| Agent 4 — judge | llama3.2:3b bounded claim-level review; Python computes RS/DS and a mandatory 7-item evidence audit. | `agent4_alignment_v1`, `agent4_deterministic_scoring_v1` |

**Documented in public competitor material:** Consensus (3-stage retrieval → rank → summarize) and Scite (full-text ingest → citation-statement extraction → deep-learning intent classification). Elicit, SciSpace and OpenEvidence publish no architecture. Semantic Scholar documents individual components.

**Comparison.** COSIN's architecture is the most explicitly *separated* of the group: retrieval, interpretation, verification and adjudication are different agents with different inputs, and the interpreter is denied the retrieval tools. No surveyed competitor separates interpretation from verification this way. But separation is a design property, not a demonstrated quality advantage — COSIN has no benchmark showing it produces better answers.

---

## 2. Data sources

| System | Literature | Chemical / compound | Drug labels | Regulatory | Licensed full text |
|---|---|---|---|---|---|
| **COSIN** | PubMed, Europe PMC (live API) | **PubChem** (identity + properties) | **DailyMed** (SPL) | **FDA IID** (excipients) | None |
| Elicit | 138M papers `[OFFICIAL]`; ClinicalTrials.gov | — | — | — | Not stated |
| Consensus | 400M works; Semantic Scholar + OpenAlex + own crawl `[OFFICIAL]` | — | — | — | BMJ (81 journals, forthcoming) |
| Scite | 323M articles, 1.6B+ citation statements, 44+ publishers `[OFFICIAL]` | — | — | FAERS, MAUDE, 510(k) (Enterprise) | **50M+ full-text sources incl. paywalled** |
| SciSpace | Google Scholar, PubMed, arXiv `[OFFICIAL]` | — | — | — | Not stated |
| OpenEvidence | 35M+ papers `[SECONDARY]` | — | — | NCCN guidelines | **NEJM, JAMA Network, Nature, Cochrane** |
| Semantic Scholar | 200–214M papers `[OFFICIAL]` | SUPP.AI (external link) | — | — | 50+ publisher partners |

**The decisive finding.** COSIN is the **only system in this comparison that joins chemical identity data and regulatory drug-label data to the literature evidence path.** Every competitor treats a drug as a string in a paper. COSIN resolves it to a PubChem CID with a formula, molecular weight, SMILES and InChIKey, and can pull the DailyMed label and FDA inactive-ingredient records.

**The decisive counter-finding.** COSIN retrieves **abstracts and metadata only**. It has no licensed full text. Scite reads 50M+ full-text sources including paywalled content; OpenEvidence has full-text NEJM/JAMA/Nature/Cochrane. A system that cannot read a methods section cannot assess a method. This is the single largest evidence-quality gap and it is commercial, not technical — it cannot be closed by writing code.

---

## 3. Evidence retrieval mechanics

| Capability | COSIN | Best competitor |
|---|---|---|
| Dense/vector retrieval | **Not implemented.** `LIMITATIONS.md` records that the no-hybrid ablation is blocked because no such component exists. | Consensus: embeddings + BM25 hybrid `[OFFICIAL]` |
| Re-ranking by source quality | Not implemented as a ranking stage; quality enters only through relevance categories | Consensus: 1,500-paper re-rank on recency, citations, journal reputation `[OFFICIAL]` |
| Agentic/adaptive search | **Yes** — bounded tool loop, model requests follow-up searches, duplicate suppression, budget caps (18 tool calls, 12 provider requests, 3 rounds, 420s) | Elicit "agent swarms" `[OFFICIAL]`, no mechanics published |
| Full-text search | No (abstracts/metadata) | Scite: citation statements extracted from full text `[OFFICIAL]` |
| Provider failure handling | **Yes** — failures recorded separately from empty results; one retry; status per provider in the audit | `[NOT DOCUMENTED]` anywhere |

COSIN's retrieval is **agentically sophisticated but lexically primitive**. It can decide what to search for next; it cannot search semantically. Competitors are the reverse. This is the most actionable engineering gap in the system.

---

## 4. Claim verification

| System | Mechanism | Verifies generated claims? |
|---|---|---|
| **COSIN** | Agent 3 runs independent searches per claim and re-reads the frozen package to test whether the claim's wording actually occurs in the records it cites (`verify_agent1_evidence`, status `GROUNDED_IN_AGENT1_EVIDENCE` / `PARTIALLY_GROUNDED` / `NOT_GROUNDED` / `NO_CITED_EVIDENCE`). Agent 4 then compares Agent 1's evidence with Agent 3's. | **Yes — a second agent independently re-retrieves and re-checks.** |
| Elicit | Supporting quotes shown alongside answers | No — human-checkable grounding |
| Consensus | Citations always attached; "checker models" filter relevance; concedes misreading is possible | Partly — relevance filtering, not claim re-verification |
| Scite | Classifies how published papers cite each other | No — verifies the *literature's* stance, not the AI's claim |
| SciSpace | "Citation-verified reports" (Advanced tier) | `[NOT DOCUMENTED]` |
| OpenEvidence | Citation labelling `[SECONDARY]` | `[NOT DOCUMENTED]` |
| Semantic Scholar | Shows closest matching source text; warns output has errors | No |

**This is COSIN's strongest genuine architectural differentiator.** No surveyed competitor runs a second, independent retrieval agent whose purpose is to test the first agent's output. Scite comes closest in spirit but answers a different question.

**Honest qualification:** the mechanism is implemented and unit-tested, but in live runs it has mostly produced `AGENT1_ONLY_NO_INDEPENDENT_SUPPORT` — it detects the absence of corroboration more often than it confirms anything. That is correct behaviour on hard queries, but it means the verification path has not yet been shown to *validate* a true claim end-to-end against real providers.

---

## 5. Counter-evidence

| System | Counter-evidence handling |
|---|---|
| **COSIN** | A dedicated counter-evidence search path runs against the user's exact hypothesis **even when Agent 2 produced no claims**; contradicting records are tracked per claim and cap the evidence score (EVS ≤ 60 with support present, ≤ 25 without). Can be disabled as an ablation. |
| Scite | **1.6B+ citation statements classified, "contrasting" is a first-class class**, alertable, and surfaced in Reference Check `[OFFICIAL]` |
| Consensus | Consensus Meter shows the yes/possibly/no distribution `[OFFICIAL]` |
| Elicit / SciSpace / OpenEvidence / Semantic Scholar | `[NOT DOCUMENTED]` |

COSIN actively *searches for* disconfirming evidence per run; Scite *has already classified* disconfirmation across the whole literature. Scite's is far more scalable; COSIN's is specific to the hypothesis asked.

---

## 6. Scientific judgment and scoring

COSIN is the only system in the comparison with an explicit, versioned, **deterministic scoring rubric**:

- **RS (relevance score)** — 7 weighted components: objective endpoint 20, compound identity 20, modification/combination 15, claim–finding correspondence 15, target/pathway 10, model/species/conditions 10, measured outcome 10. Capped at 50 when a requested chemical modification is not documented in the cited studies.
- **DS (decision score)** — `100 × (SUPPORTED + 0.5 × PARTIALLY_SUPPORTED) / (SUPPORTED + PARTIALLY_SUPPORTED + CONTRADICTED)`. `MIXED_EVIDENCE` is excluded from the denominator and blocks approval.
- **EVS / ARS** — per-claim evidence-validation and answer-relevance scores computed from grounding, source relevance, independent support and verification completeness.
- **Mandatory 7-item evidence audit** — compound identity, modification/combination, experimental endpoint, model/species, study type, measured outcomes, conclusion scope. Incomplete audit blocks approval.

No competitor publishes a comparable rubric. Consensus's Meter is the nearest analogue and is a vote count, not a weighted multi-dimensional assessment.

**Honest qualification:** the rubric is deterministic and reproducible, but its weights are **unvalidated**. No expert has confirmed that a COSIN RS of 72 means anything scientifically. It is a self-consistent measurement of its own criteria.

---

## 7. Abstention

| System | Abstention |
|---|---|
| **COSIN** | **Engineered and enforced in Python.** Approval requires: valid Agent 2 claims, completed Agent 3 verification, a complete audit, and no contradicted/mixed outcomes. Missing prerequisites produce `ABSTAIN` / `NEEDS_MORE_EVIDENCE` with `NOT_EVALUABLE` scores rather than a confident answer. The model cannot override it. |
| Consensus | States it will say when nothing relevant is found `[OFFICIAL]` |
| OpenEvidence | Reported to decline unsettled questions `[SECONDARY]` |
| Others | `[NOT DOCUMENTED]` |

COSIN's abstention is the most rigorous found — it is a *gate in code*, not a prompt instruction. It is also the behaviour most likely to frustrate a user, because in observed runs it fires often.

---

## 8. Local execution, traceability, reproducibility

| Property | COSIN | Any competitor |
|---|---|---|
| Runs entirely on local hardware | **Yes** — Ollama, ChemLLM-7B Q4_K_M + llama3.2:3b | **None.** All six are cloud SaaS. |
| Query text never leaves the machine | Partly — the query reaches public APIs (PubMed etc.), but **no LLM provider sees it** | No |
| Per-run audit JSON | **Yes** — `cosin.research-run.v1`, 186 runs stored, with stage timings, provider status, tool-call history, prompt/router versions, model config and ablation flags | `[NOT DOCUMENTED]` |
| Frozen evidence package with integrity digest | **Yes** — SHA-256 over canonical JSON, re-verified after Agents 1, 2 and 4; mutation fails the run | `[NOT DOCUMENTED]` |
| Offline evidence replay | **Partly** — fixed evidence snapshots exist under `data/processed/evaluations/` with `source_snapshot_sha256`, enabling repeatable offline scoring. Scientific labels remain unreviewed. | No |
| Ablation configuration matrix | **Yes** — `cosin.ablation-matrix.v1`, seed 20261209, variants marked executable/blocked with reasons | No |
| Open source | The code is the user's own; no licence declared in the surveyed material | Semantic Scholar publishes open datasets/code (S2ORC, S2AND, SPECTER2) |

**This is COSIN's second genuine differentiator and the one that is fully delivered.** A COSIN run is replayable and auditable at a level no commercial competitor offers, because no commercial competitor exposes its internals. For regulated pharma work — where "show me why the system said that" is a compliance requirement — this is substantive.

---

## 9. Where the technology actually stands

| Dimension | COSIN position |
|---|---|
| Architectural separation of concerns | **Ahead** of all six |
| Claim verification by an independent agent | **Ahead** — unique mechanism |
| Deterministic query understanding | **Ahead** — no competitor documents anything comparable |
| Auditability / reproducibility | **Ahead**, decisively |
| Local/offline execution and privacy | **Ahead**, uniquely |
| Chemical + regulatory data integration | **Ahead**, uniquely |
| Abstention rigour | **Ahead** |
| Retrieval quality (semantic search, ranking) | **Behind** — no dense retrieval at all |
| Corpus scale and full-text access | **Far behind** — abstracts only, no licensed content |
| Model capability | **Far behind** — a quantized 7B local model vs. frontier commercial models |
| Latency | **Far behind** — 500–760s per run vs. interactive competitors |
| Demonstrated accuracy | **Unknown** — `NOT_EVALUABLE`, no expert labels |
| Usability and feature breadth | **Behind** — single Streamlit app vs. full product suites |
