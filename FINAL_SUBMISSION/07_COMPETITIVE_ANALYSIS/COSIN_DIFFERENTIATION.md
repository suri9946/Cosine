# COSIN differentiation

**Prepared:** 2026-12-27 · **Competitor sources accessed:** 2026-12-27

This document separates what COSIN **actually does that nobody else does** from what it merely *does differently*, and from what it claims but has not demonstrated. Every differentiator is rated for whether it is **delivered** (working now), **partial** (implemented but not yet producing value in live runs) or **aspirational** (designed, not demonstrated).

---

## 1. Differentiators that are real and uncontested

### 1.1 Chemical and regulatory data joined to the evidence path — **DELIVERED**

COSIN resolves a drug name to a PubChem CID with formula, molecular weight, SMILES and InChIKey, and can retrieve the DailyMed structured product label and FDA inactive-ingredient records — all inside the same run, cited with the same provenance as the literature.

**Competitive position:** none of Elicit, Consensus, Scite, SciSpace, OpenEvidence or Semantic Scholar integrates compound identity, chemical structure or drug-label data. For every one of them a drug is a string that appears in a paper. Scite offers FAERS/MAUDE/510(k) at Enterprise tier, which is post-market safety-signal data, not chemical identity.

**Why it matters:** it allows questions no competitor can even parse correctly — "adding a fluorine group to aspirin" is a chemical modification of a specific molecule, not a phrase to match. COSIN's Agent 0 extracts the parent compound, the modification operation, the functional group and the fact that the position is unspecified. A keyword system cannot distinguish "fluorinated aspirin" from "aspirin-triggered lipoxin containing a fluoro analog".

**Honest limit:** chemical identity is retrieved and used for isolation and scoring, but COSIN does not compute chemistry. There is no structure-activity modelling, no property prediction, no docking, no retrosynthesis.

---

### 1.2 Independent claim verification by a separate agent — **PARTIAL**

Agent 2 interprets evidence. Agent 3 — which has never seen Agent 2's reasoning, plan or tool history — independently searches PubMed and Europe PMC for each claim, **and** deterministically re-reads the frozen evidence package to test whether the claim's wording actually occurs in the records it cites, returning `GROUNDED_IN_AGENT1_EVIDENCE`, `PARTIALLY_GROUNDED`, `NOT_GROUNDED` or `NO_CITED_EVIDENCE`. Agent 4 then compares Agent 1's evidence against Agent 3's and classifies each claim as corroborated, contradicted, mixed, Agent-1-only or ungrounded.

**Competitive position:** unique. Elicit shows quotes for a human to check. Consensus filters relevance with "checker models". Scite classifies how published papers cite each other. None runs a second independent retrieval agent whose job is to test the first agent's output.

**Why it is only PARTIAL:** before the 2026-12-27 fixes it mostly reported `AGENT1_ONLY_NO_INDEPENDENT_SUPPORT`, because Agent 2 produced no claims to verify. After the fixes it adjudicates real claims end to end — the aspirin query yielded three `PARTIALLY_SUPPORTED` and two `NEUTRAL` verdicts with per-claim EVS and ARS. It is still rated PARTIAL because no claim has yet been independently corroborated to `SUPPORTED` against live providers.

---

### 1.3 Deterministic, reproducible, versioned scoring — **DELIVERED**

- **RS** — seven weighted components (endpoint 20, compound identity 20, modification 15, claim–finding correspondence 15, target/pathway 10, model/species 10, measured outcome 10), capped at 50 when the requested modification is undocumented in the cited studies.
- **DS** — `100 × (SUPPORTED + 0.5 × PARTIALLY_SUPPORTED) / (SUPPORTED + PARTIALLY_SUPPORTED + CONTRADICTED)`; `MIXED_EVIDENCE` excluded from the denominator and blocking approval; reported `NOT_EVALUABLE` rather than 0 when undefined.
- **EVS / ARS** — per claim, from grounding, source relevance, independent support and verification completeness, with explicit caps (EVS ≤ 25 for a claim absent from its own citations; ARS ≤ 50 when a requested modification is unaddressed).
- **Mandatory seven-item audit** — compound identity, modification/combination, endpoint, model/species, study type, measured outcomes, conclusion scope.

Every number is computed in Python from stored data and can be recomputed from the audit file without re-running any model.

**Competitive position:** no competitor publishes a scoring rubric. Consensus's Meter is a vote count across papers. This is a real methodological differentiator for regulated work, where "why 72?" must have an answer.

**Honest limit:** the rubric is **internally consistent but externally unvalidated**. No expert has confirmed that RS 72 means anything scientifically. It measures conformance to its own criteria.

---

### 1.4 Fail-closed abstention as a code gate — **DELIVERED (and currently over-firing)**

Approval requires valid claims, completed verification, a complete audit, and no contradicted or mixed outcomes. The model cannot override any of it; when the Judge model's output is invalid, deterministic scoring takes over and approval is withheld rather than granted.

**Competitive position:** only Consensus states a refusal behaviour `[OFFICIAL]` and only OpenEvidence is reported to have one `[SECONDARY]`. Neither documents an enforceable mechanism.

**The double edge:** in the 2026-12-27 evaluation this gate fired on **every single query**. Rigour that never yields an answer is indistinguishable from failure. See `COMPETITIVE_ANALYSIS_REPORT.md` §4.

---

### 1.5 Local execution and data privacy — **DELIVERED**

Both models run under Ollama on the user's hardware. No query text, hypothesis or intermediate reasoning reaches any LLM provider.

**Competitive position:** all six competitors are cloud SaaS. For a pharma team whose question *is* the intellectual property — "does fluorinating our lead compound improve its selectivity?" — sending that to a vendor is often prohibited. COSIN is the only option in this comparison that does not.

**Honest limit:** literature queries still go to public APIs (PubMed, Europe PMC, PubChem), so the *topic* leaves the machine even though the hypothesis and reasoning do not.

---

### 1.6 End-to-end auditability and reproducibility — **DELIVERED**

Per-run `cosin.research-run.v1` audit (186 stored) recording stage timings, per-provider status, the full tool-call history with actual queries, prompt and router versions, model configuration and ablation flags; a SHA-256-frozen evidence package re-verified after Agents 1, 2 and 4 with mutation failing the run; a versioned ablation matrix (seed 20261209) that marks non-executable variants with reasons; and evidence snapshots with `source_snapshot_sha256` for offline replay.

**Competitive position:** uncontested, because no commercial competitor exposes its internals at all.

---

### 1.7 Deterministic query understanding — **DELIVERED**

Agent 0 (`agent0_deterministic_router_v6`) makes no model call and no network call. Every extracted entity carries character offsets into the user's original text and is validated against it. It cannot invent a compound, because it has no generative component.

**Competitive position:** no competitor documents how a query is parsed. For COSIN this is the structural reason compound isolation can be guaranteed rather than hoped for.

---

## 2. Differentiators that are real but not advantages yet

| Capability | Status | Why not yet an advantage |
|---|---|---|
| Agentic tool-calling retrieval (13 typed tools, bounded budgets) | Implemented | ChemLLM-7B drives it poorly — repeats queries, emits invalid JSON; Python gap-fill carries most searches. The architecture is sound; the model is not strong enough to exploit it. |
| Five-level evidence relevance tiering | Implemented | Correctly classifies, but in practice almost everything lands in `INDIRECT_MECHANISTIC_EVIDENCE` or below, which then blocks claim formation. |
| Counter-evidence search per hypothesis | Implemented | Runs reliably; Scite's 1.6B pre-classified statements dwarf it in coverage. |
| Compound isolation | Implemented and tested | A correctness guarantee rather than a user-visible benefit. |
| Offline evidence replay | Partial | Snapshots exist with hashes; scientific labels are unreviewed, so replay proves determinism, not accuracy. |

---

## 3. Claims COSIN should **not** make

Stating these would be inaccurate and would undermine the credible differentiators above:

- ❌ "More accurate than Elicit / Consensus / OpenEvidence." COSIN has **no** expert-validated accuracy. Its own `LIMITATIONS.md` says decision accuracy is unknown.
- ❌ "Comprehensive literature coverage." It retrieves abstracts from two literature providers per run, with no corpus of its own.
- ❌ "Validated scientific judgment." The rubric is unvalidated; the Judge model frequently returns invalid output and is replaced by deterministic scoring.
- ❌ "Production ready." Every query in the 2026-12-27 evaluation abstained.
- ❌ "Faster than manual review." 2–13 minutes per query for an abstention is not yet a time saving.

---

## 4. The defensible positioning

COSIN is **not** a better literature search engine, and it should not be sold as one — it would lose to Consensus on retrieval, to Scite on full text, to Elicit on workflow and to OpenEvidence on clinical authority.

The defensible position is narrower and real:

> **An auditable, locally-executed evidence-verification system for chemical and pharmaceutical hypotheses, which refuses to answer rather than guess, and whose every conclusion can be reproduced from a stored run.**

Four things make that position defensible, and no competitor currently holds any of them:
1. Chemical identity and drug-label data in the evidence path.
2. Verification of claims by an independent agent.
3. Deterministic scoring reproducible from an audit file.
4. Local execution with no LLM provider in the loop.

**The condition.** This position is only defensible once the system reliably *answers* well-supported questions. That precondition was met on 2026-12-27: the Priority 1 fixes took the battery from zero scored runs to three, with the remaining three abstentions correct. The next conditions are retrieval quality and latency, not claim production.
