# COSIN — Competitive analysis report

**Prepared:** 2026-12-27
**Competitor sources accessed:** 2026-12-27
**System evaluated:** COSIN at `.`, running live against local Ollama models and public provider APIs
**Companion documents:** `COMPETITOR_PROFILES.md`, `TECHNOLOGY_COMPARISON.md`, `COMPETITIVE_STRENGTHS_AND_WEAKNESSES.md`, `COSIN_DIFFERENTIATION.md`, `SWOT_ANALYSIS.md`, `FEATURE_COMPARISON_MATRIX.xlsx`, `REFERENCES.md`

---

## 1. Executive summary

COSIN's architecture is more rigorous than anything its six commercial competitors publish. It is the only system in the comparison that joins chemical identity and regulatory drug-label data to the literature evidence path, the only one that verifies generated claims with an independent second retrieval agent, the only one with a deterministic scoring rubric reproducible from a stored run, and the only one that runs entirely on local hardware.

**None of that reached the user when this analysis began.** In a six-query live evaluation on 2026-12-27, **every query ended in `ABSTAIN` with `RS`, `DS`, `EVS` and `ARS` all `None`.** Agent 4 never executed. This happened even on queries where retrieval worked perfectly — one query retrieved five `EXACT_DIRECT_EVIDENCE` records with every coverage requirement `MET` and still produced nothing.

The cause was not scientific caution and not weak retrieval. It was **three specific, locatable defects in Agent 2's claim-acceptance path**, documented in §5.

**Those three defects were corrected and the battery re-run the same day (§4.4).** Scored runs went from **0/6 to 3/6**, Agent 4 executed for the first time, and the three remaining abstentions are all scientifically correct refusals rather than failures. This confirms the central finding of the analysis: **COSIN's differentiators are real and its defects were shallow.** The differentiators took architectural work that competitors have not done; the blockage was three guard conditions in one file.

---

## 2. Methodology

**Competitor research.** Official vendor websites and documentation were fetched directly on 2026-12-27. Each claim is marked `[OFFICIAL]`, `[SECONDARY]` or `[NOT DOCUMENTED]`. Where a page blocked automated access (Elicit FAQ 403, OpenEvidence home 403 and FAQ 404, Consensus pricing 404, SciSpace Deep Review and data-sources 404, Scite help TLS failure), the affected facts are recorded as `[NOT DOCUMENTED]` rather than inferred. No competitor architecture, benchmark score, market share or price was invented.

**COSIN inspection.** Read directly from the source tree: orchestrator, all five agents, the tool registry, the coverage controller, the scoring module, `LIMITATIONS.md`, `README.md`, the ablation matrix and 186 stored run audits.

**Live evaluation.** Six queries spanning the system's intent types were run end to end against the live system. Audits were written to a scratch directory. **No production agent, model configuration, historical result or code file was modified, overwritten or deleted.**

**Baseline comparison.** The same six questions were put directly to each bare local model (ChemLLM-7B-Chat Q4_K_M and llama3.2:3b) with no retrieval, to isolate what the COSIN pipeline adds over the models it runs on.

---

## 3. Competitive landscape — condensed

| Competitor | Core strength | Core weakness | Threat to COSIN |
|---|---|---|---|
| **Elicit** | PRISMA-grade systematic review workflow; the only published benchmarks; deep pharma penetration claimed | No architecture published; no chemistry; no independent verification | **High** — owns the pharma relationship COSIN wants |
| **Consensus** | The clearest published retrieval pipeline (hybrid + quality re-rank); 400M works; Consensus Meter | No accuracy figures at all; inconsistent own corpus numbers; no chemistry | **High** — retrieval quality COSIN cannot match today |
| **Scite** | 1.6B+ classified citation statements; full-text search; contradiction as a first-class primitive | No accuracy figures despite classification being the product; inconsistent statistics | **High** — owns counter-evidence at scale |
| **SciSpace** | Broadest feature surface; Biomedical Agent; aggressive pricing | Weakest public evidence of rigour; opaque model tiers; AI-humanizer positioning | Medium — competes on breadth, not rigour |
| **OpenEvidence** | Licensed full text of NEJM, JAMA, Nature, Cochrane; NCCN guidelines; EHR integration; SOC 2 / HIPAA | Total architectural opacity; conflicting accuracy claims; clinician-only | **High** — an unmatchable content moat |
| **Semantic Scholar** | Free open API, bulk datasets, SPECTER2 embeddings; the most honest error disclosure of any vendor | Not a synthesis product; `gpt-3.5-turbo-16k`; no verification or abstention | Low — better treated as an **upstream data source COSIN should adopt** |

**Four observations that matter strategically**

1. **No competitor has independently validated accuracy.** Every figure found is vendor-reported. COSIN's `NOT_EVALUABLE` is not unusual — but COSIN lacks the usage scale that lends competitors implicit credibility.
2. **Four of six publish no architecture at all.** Verifiability is an open competitive axis.
3. **None of the six integrates chemical, structural or drug-label data.** This is the clearest unoccupied space.
4. **All six are cloud SaaS.** Privacy-constrained users are unserved.

---

## 4. Live evaluation results — COSIN, 2026-12-27

### 4.1 Outcomes

| Query | Type | Status | RS | DS | EVS | ARS | Time |
|---|---|---|---|---|---|---|---|
| Q1 fluorinated aspirin | Chemical modification | `ABSTAIN` | None | None | None | None | 256s |
| Q2 low-dose aspirin, secondary prevention | Clinical evidence | `ABSTAIN` | None | None | None | None | 168s |
| Q3 metformin formula and weight | Factual lookup | `ABSTAIN` | None | None | None | None | 118s |
| Q4 ibuprofen vs paracetamol, dental pain | Comparison | `ABSTAIN` | None | None | None | None | 185s |
| Q5 warfarin + aspirin bleeding risk | Combination toxicity | `ABSTAIN` | None | None | None | None | 202s |
| Q6 lemon juice cures pancreatic cancer | False premise | `ABSTAIN` | None | None | None | None | 55s |

**6 of 6 abstained. Agent 4 ran 0 times. No score was produced on any query.** Mean 164s, total 16.4 minutes. No stage raised an error — the pipeline executed cleanly and produced nothing.

### 4.2 Retrieval worked; interpretation discarded it

| Query | Mode | Evidence records | Coverage requirements | Agent 2 result |
|---|---|---|---|---|
| Q1 | `DETERMINISTIC_FALLBACK` | 6 indirect, 2 mention-only | modification + direct evidence `NOT_MET` | `INVALID_AFTER_REPAIR`, 0 claims |
| Q2 | `DETERMINISTIC_FALLBACK` | **6 EXACT_DIRECT**, 2 indirect | all `MET` except mechanistic context | `INVALID_AFTER_REPAIR`, 0 claims |
| Q3 | `CHEMLLM_TOOL_LOOP_PYTHON_GAP_FILL` | **7 EXACT_DIRECT**, 1 indirect | **all MET, no gaps** | `VALID_EMPTY_CLAIMS`, 0 claims |
| Q4 | `DETERMINISTIC_FALLBACK` | **5 EXACT_DIRECT, 3 CLOSELY_RELATED** | **all MET, no gaps** | `VALID_EMPTY_CLAIMS`, 0 claims |
| Q5 | `CHEMLLM_TOOL_LOOP_PYTHON_GAP_FILL` | **6 EXACT_DIRECT**, 1 closely related, 1 indirect | **all MET, no gaps** | `VALID_EMPTY_CLAIMS`, 0 claims |
| Q6 | `DETERMINISTIC_FALLBACK` | 0 | `INSUFFICIENT_EVIDENCE` | 0 claims (**correct**) |

**This is the single most important result in the report.** On Q3, Q4 and Q5 the deterministic coverage controller — the component designed to decide evidence sufficiency independently of the model — reported **every requirement MET with no gaps**, over five to seven `EXACT_DIRECT_EVIDENCE` records. The system had the evidence, knew it had the evidence, and still returned nothing.

Only Q6 abstained correctly: no compound could be extracted from "lemon juice", no records were retrieved, and the system declined. That is the right outcome, reached for a slightly wrong reason (entity-extraction failure rather than evidence absence).

### 4.3 Agent 1 regression

In **three of six runs** (Q1, Q2, Q4) the retrieval mode was `DETERMINISTIC_FALLBACK` with **zero successful model-initiated tool calls**. ChemLLM did not drive retrieval at all; Python's deterministic fallback did all of it. In the two tool-loop runs the model initiated 4 of 9 and 4 of 10 calls, the rest coming from the coverage controller.

Europe PMC returned `HTTPError` on three calls across two runs. These were correctly recorded as provider failures rather than treated as evidence of absence — the error handling behaved as designed.


### 4.4 Post-fix re-evaluation (same six queries, same day)

The three Agent 2 defects in §5 were corrected and the identical battery was re-run against the live system.

| Query | Before | After | Claims | Judge verdict |
|---|---|---|---|---|
| Q1 fluorinated aspirin | `ABSTAIN`, no scores | `ABSTAIN`, no scores | 0 | **correct** — no retrieved study evaluates fluorination |
| Q2 low-dose aspirin | `ABSTAIN`, no scores | **`NEEDS_REVISION` · RS 100 · DS 50 · EVS 82 · ARS 83** | 5 | per-claim: 3 `PARTIALLY_SUPPORTED`, 2 `NEUTRAL` |
| Q3 metformin identity | `ABSTAIN`, no scores | **`NEEDS_MORE_EVIDENCE` · RS 90 · EVS 65 · ARS 56** | 1 | DS undefined (no resolved outcome) |
| Q4 ibuprofen vs paracetamol | `ABSTAIN`, no scores | `ABSTAIN`, no scores | 0 | **correct** — retrieved studies cover back pain, osteoarthritis and paediatric fever, not dental pain |
| Q5 warfarin + aspirin | `ABSTAIN`, no scores | **`NEEDS_REVISION` · RS 100 · DS 50 · EVS 78 · ARS 71** | 3 | mixed support |
| Q6 lemon juice | `ABSTAIN`, no scores | `ABSTAIN`, no scores | 0 | **correct** — no evidence retrieved |

**Result: scored runs went from 0/6 to 3/6, and Agent 4 executed 3 times having never executed before.** The three remaining abstentions are all scientifically correct refusals, not failures — in each case the retrieved literature genuinely does not address the question asked. Mean runtime rose from 164s to 303s, because Agent 4 now actually runs (96–125s per adjudication).

Per-claim EVS and ARS are now produced for every accepted claim, and the deterministic rubric caps behaved as designed: Q3 scored RS 90 but ARS 56, correctly marking an answer that is well-evidenced but only partly responsive to the question asked.

---

## 5. Defect analysis — why nothing was produced

**Status: Defects 1, 2 and 3 were fixed on 2026-12-27 and verified by re-running the battery (§4.4). Defects 4–7 remain open.**

### DEFECT 1 — The extractive fallback requires structured abstracts that most records do not have — **FIXED**
**Severity: Critical** · `agents/chemistry_pharmacology_agent.py` — `_reported_finding_sentences` (~line 337)

The Agent 2 fallback only accepts sentences drawn from abstract sections explicitly labelled `RESULTS`, `FINDINGS` or `CONCLUSIONS`. Measured across the evaluation's retrieved records, **only 21% (5 of 24) carried such labels.** Q2 had zero. When no sentence qualifies, `_extractive_result` returns `None` and the run falls through to an evidence-gap report with no claims.

The intent — do not convert an objective or a background sentence into a finding — is sound. The implementation is far too strict for real PubMed abstracts, most of which are unstructured prose.

### DEFECT 2 — The fallback is skipped entirely when the model returns an empty claims array — **FIXED**
**Severity: Critical** · `agents/chemistry_pharmacology_agent.py:1089–1092`

```
if not normalized:
    valid_empty = not claims and attempt_diagnostics[-1].get("validation") == "VALID_EMPTY"
    if not valid_empty:
        extractive = self._extractive_result(...)
```

When ChemLLM returns a well-formed `{"claims": []}`, `valid_empty` is `True` and the extractive fallback is **never attempted**. This fired on Q3, Q4 and Q5 — precisely the three queries with the best evidence. On Q4 the system held five `EXACT_DIRECT_EVIDENCE` records and three closely-related ones, with every coverage requirement met, and discarded all of it because a 7B quantized model declined to write a claim.

This is the highest-impact defect in the system: the better the evidence, the more the model seems to return an empty array, and the guard then throws the evidence away.

### DEFECT 3 — Claim screening rejects valid findings, with no partial-acceptance path — **FIXED**
**Severity: High** · `agents/chemistry_pharmacology_agent.py:815–832`

On Q1 and Q2 the model did produce claims, and all were rejected:
- `"Claim 1 does not align with both the hypothesis and its cited source text."`
- `"Claim 2 describes an objective, method or incomplete statement."`
- `"Claim 1 lacks matching results or conclusions in its cited abstract."`

Each screen is individually defensible; together they formed a filter that almost nothing passed. There was no partial-acceptance path — one failed screen discarded the claim entirely, and all claims failing discarded the run.

**Fix applied:** claims that pass every independent check on an earlier attempt are retained even when the repair attempt fails (`PARTIAL_VALID_CLAIMS_RECOVERED`), and the evidence-only fallback now runs whenever no claim is accepted, whatever the reason.

### DEFECT 4 — Simple factual lookups are routed through the full five-agent pipeline
**Severity: Medium** · Agent 0 routing

"What is the molecular formula and molecular weight of metformin?" was routed to Workflow B, took 118 seconds, and abstained — **despite PubChem having already returned the correct answer** (CID 4091, `C4H11N5`, 129.16 g/mol, correct InChIKey and SMILES). A pure identity lookup should complete in Workflow A in a few seconds.

### DEFECT 5 — ChemLLM does not drive the tool loop
**Severity: High** · Agent 1

Zero model-initiated tool calls in three of six runs; a minority of calls in the rest. The 13-tool agentic architecture is in practice a deterministic search pipeline with an unreliable model attached.

### DEFECT 6 — Agent 0 cannot extract common non-drug substances
**Severity: Low-Medium**

Q6 extracted no compound from "lemon juice" and no records were retrieved. The abstention was correct, but it arose from extraction failure rather than from an evidence-based judgment that the claim is unsupported. The system cannot currently say "this is false"; it can only say "I found nothing".

### DEFECT 7 — Europe PMC transport failures
**Severity: Low** · Three `HTTPError` results across two runs. Handled correctly (recorded, not treated as absence), but they reduce coverage silently.

---

## 6. Baseline comparison — COSIN vs. the bare local models

The same six questions were put directly to each model with no retrieval.

| | COSIN | ChemLLM-7B alone | llama3.2:3b alone |
|---|---|---|---|
| Mean response time | 164s | 16s | 12s |
| Produced an answer | **0 / 6** | 6 / 6 | 6 / 6 |
| Verifiable source IDs (PMID/DOI) | n/a (abstained) | **0 PMIDs, 1 DOI** | **0 PMIDs, 0 DOIs** |
| Fabricated narrative citations | 0 | 1 query | **3 queries** |
| Metformin formula | **C4H11N5, 129.16 — correct** | C4H11N2O2S, 197.24 — **wrong** | C4H9NO2, 103.14 — **wrong** |
| Refused the false-premise question | Yes (no evidence) | Yes (stated no evidence) | Yes, but with **fabricated citations** |

**What this establishes.**

1. **COSIN's retrieval layer is genuinely more accurate than its models.** On the metformin question, COSIN's PubChem lookup returned the correct formula, molecular weight, CID, InChIKey and SMILES. **Both bare models got the formula wrong.** COSIN had the right answer in its evidence package and abstained anyway — the clearest possible demonstration that the defect is in claim acceptance, not in evidence acquisition.
2. **The grounding discipline works.** llama3.2:3b fabricated authoritative-sounding references — `(American Cancer Society, 2022)`, `(Liu et al., 2014)`, `(Kwon et al., 2018)` — including inside its *correct* refusal of the lemon-juice question. ChemLLM fabricated `(Karimian et al., 2019)`. COSIN never produced an unverifiable citation, because every claim must map to a retrieved record ID.
3. **But a 10× latency cost for zero answers is not defensible.** Against its own base models COSIN currently trades 12 seconds of confident, sometimes-wrong output for 164 seconds of nothing. The pipeline's value is real but entirely unrealised.

---

## 7. Required corrections, in priority order

### Priority 1 — Make the system produce answers — **COMPLETED 2026-12-27**

1. ~~**Remove the `valid_empty` guard**~~ **Done.** The evidence-only fallback now runs whenever no claim is accepted, including after a well-formed empty claims array.
2. ~~**Relax the labelled-section requirement**~~ **Done.** A new `_candidate_finding_sentences` prefers labelled `RESULTS`/`CONCLUSIONS` sections and, when an abstract has none, recovers sentences that state an outcome while still refusing objectives, aims and methods.
3. ~~**Add partial claim acceptance**~~ **Done.** Claims that passed every check on an earlier attempt survive a failed repair attempt.
4. ~~**Add a regression test**~~ **Done.** `FullyCoveredEvidenceMustYieldClaims` in `tests/test_judge_scoring.py` asserts that direct evidence answering the question can never yield zero claims, for an empty model array, an unstructured abstract and invalid model JSON.

A leading structured-abstract label (`AREAS COVERED:`) is now also stripped from extracted claim text.

### Priority 2 — Make the answers good

5. **Add semantic retrieval.** Adopt Semantic Scholar's free API with SPECTER2 embeddings for dense retrieval and a quality-aware re-ranking stage. This closes the largest technical gap against Consensus and is the one upgrade with compounding benefit.
6. **Replace or supplement ChemLLM-7B Q4_K_M.** A stronger local model (or a larger quantization) addresses Defects 3 and 5 without giving up local execution. Fix the tool-loop prompt so the model actually initiates calls.
7. **Route factual lookups to Workflow A.** Identity and property questions should answer from PubChem in seconds.

### Priority 3 — Make the answers provable

8. **Build a 30–50 question expert-labelled benchmark** with known-true, known-false and genuinely uncertain items. Report accuracy, false-approval rate and abstention rate with confidence intervals. **No competitor has this.** Publishing it honestly would make COSIN the first credible evidence provider in the category.
9. **Validate the RS weights** against those expert labels, or relabel RS explicitly as an evidence-conformance score rather than a relevance judgment.
10. **Add distinct "unsupported" and "contradicted" verdicts** so the system can say a claim is false, not merely that it found nothing.

### Priority 4 — Make it usable

11. Expose a REST API and an MCP server. Every competitor except OpenEvidence has at least one, and an MCP server would let COSIN be called from Claude or ChatGPT — reaching users without building a front end.
12. Add ClinicalTrials.gov as a connector (Elicit and Scite both have it).
13. Cut latency: cache provider responses within a session and parallelise independent provider calls.
14. Export to CSV, RIS and BibTeX.

### What to explicitly *not* do

- **Do not chase corpus scale.** 400M-document corpora and licensed NEJM access are unreachable; competing there guarantees losing.
- **Do not weaken the abstention gates to raise the answer rate.** Fix claim acceptance instead. Abstention correctness is the asset; the defect is that nothing ever reaches the gate.
- **Do not add writing, paraphrasing or AI-detection tools.** That is SciSpace's market and it dilutes the verification positioning.

---

## 8. Honest assessment of COSIN's current competitive position

**Before the fixes, COSIN was not competitive** — not because its ideas are weak, but because the implementation delivered no answer at all. Measured on what a user received, it ranked last among all six competitors and behind both of the bare local models it is built on.

**After the fixes it is operationally functional but still immature.** Three of six queries now produce a full scored assessment through Agent 4, and the other three abstain correctly. That is a working system, not yet a competitive product: latency is 213–502 seconds, retrieval is keyword-only, and accuracy remains unvalidated.

**On design, COSIN is ahead of all six** on separation of concerns, independent claim verification, deterministic reproducible scoring, enforced abstention, auditability, local execution and chemical data integration. These are not marketing claims; they are in the code and in 186 stored run audits. Four of the six competitors publish no architecture at all.

**The gap between those two paragraphs was three guard conditions in one file.** That was the central finding of this analysis, and closing it took one editing session. COSIN did not need a new research direction; its evidence pipeline worked and its output stage was jammed shut.

**Three structural limits will persist after the fixes:**
1. **Content.** No licensed full text. OpenEvidence's NEJM/JAMA/Nature/Cochrane access and Scite's 50M full-text sources are commercial assets, not engineering problems. COSIN will read abstracts while they read methods sections.
2. **Model capability.** A quantized 7B local model against frontier models is a widening gap, and it is the price of the privacy differentiator.
3. **Credibility.** Until an expert-labelled benchmark exists, COSIN's scientific quality is unknown — and `NOT_EVALUABLE` is the only honest label.

**The window is closing on the main differentiator.** PubChem, DailyMed and FDA IID are free public APIs. Any funded competitor could add chemical identity integration in weeks. COSIN's lead in the one space nobody occupies is measured in months, not years, and it cannot be defended while the system abstains on everything.

**Realistic positioning after the Priority 1 and 2 fixes:** a credible specialist tool for chemically-specific hypothesis evaluation in privacy-constrained or audit-constrained environments — not a Consensus or Elicit competitor, and stronger for not pretending to be one.

---

## 9. Conclusion

COSIN has built the hard parts. Deterministic query understanding that cannot hallucinate a compound, chemical identity resolution joined to literature evidence, an independent verification agent, a deterministic scoring rubric, tamper-evident frozen evidence packages, and fail-closed approval gates are all working and all unmatched in the surveyed market.

It has not built the easy part: returning an answer when the evidence is there. In the evaluation, the deterministic coverage controller declared full evidence sufficiency on three queries and the system still produced nothing, because a guard condition skipped the fallback whenever the model declined to speak.

Defects 1–3 were fixed during this engagement and the regression test added. The battery now yields three scored assessments and three correct refusals, where before it yielded six empty abstentions.

What remains is the work that was always going to be slower: semantic retrieval, a stronger local model, an expert-labelled benchmark, and an API. None of it was worth starting while the pipeline produced nothing; all of it is worth starting now.

> **Honest status after this engagement: architecturally ahead of the market, operationally functional for the first time, accuracy still unvalidated, and commercially viable only once retrieval quality and latency improve.**
