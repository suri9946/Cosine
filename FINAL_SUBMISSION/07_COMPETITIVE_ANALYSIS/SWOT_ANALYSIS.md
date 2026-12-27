# SWOT analysis — COSIN

**Prepared:** 2026-12-27 · **Competitor sources accessed:** 2026-12-27
Grounded in the source tree, the 2026-12-27 live evaluation, `LIMITATIONS.md`, and the competitor findings in `COMPETITOR_PROFILES.md`. Nothing here is aspirational unless labelled as such.

---

## STRENGTHS (internal, positive — verified)

| # | Strength | Evidence |
|---|---|---|
| S1 | **Chemical + regulatory data in the evidence path** — PubChem identity/properties, DailyMed labels, FDA IID excipients | 13 registered tools in `agents/agent1_tools.py`; no competitor has any equivalent |
| S2 | **Independent claim verification by a separate agent** | Agent 3 `verify_agent1_evidence` + per-claim re-retrieval; unique in the surveyed set |
| S3 | **Deterministic, versioned, reproducible scoring** | RS (7 weighted components), DS formula, EVS/ARS, `agent4_deterministic_scoring_v1` |
| S4 | **Fail-closed abstention enforced in code** | Approval gates in `orchestrator.py`; model cannot override |
| S5 | **Full local execution; no query reaches an LLM provider** | Ollama-only; all six competitors are cloud SaaS |
| S6 | **End-to-end auditability** | `cosin.research-run.v1`, 186 stored runs, SHA-256 frozen packages re-verified three times per run |
| S7 | **Deterministic query understanding with span traceability** | `agent0_deterministic_router_v6` — no model, no network, cannot hallucinate entities |
| S8 | **Compound isolation** | Study drugs cannot become requested drugs; tested guard against evidence drift |
| S9 | **Mandatory 7-item evidence audit gating approval** | No competitor documents anything comparable |
| S10 | **Reproducibility infrastructure** | Versioned ablation matrix (seed 20261209), evidence snapshots with SHA-256, 39 test modules |
| S11 | **Honest self-documentation** | `LIMITATIONS.md` is franker than any vendor page surveyed |
| S12 | **Zero marginal cost per query** | No per-seat or per-token billing; competitors charge $12–$229/user/month |

---

## WEAKNESSES (internal, negative — verified, not hypothesised)

| # | Weakness | Severity | Evidence |
|---|---|---|---|
| W1 | ~~The pipeline abstains on essentially every query~~ **FIXED 2026-12-27.** Scored runs went from 0/6 to 3/6; the remaining three abstentions are scientifically correct | ~~Critical~~ Resolved | Post-fix re-evaluation |
| W2 | ~~The extractive fallback cannot fire on most real abstracts~~ **FIXED.** Findings are now recovered from unstructured abstracts while objectives and methods are still refused | ~~Critical~~ Resolved | `_candidate_finding_sentences` |
| W3 | ~~The fallback is skipped when the model returns an empty claims array~~ **FIXED.** The fallback now runs whatever the model returns | ~~Critical~~ Resolved | `valid_empty` guard removed |
| W1b | **Claim quality depends on an extractive fallback, not on model reasoning** — in all three scored runs the accepted claims came from verbatim extraction, because ChemLLM produced no usable claims of its own | High | Post-fix audits |
| W2b | **Latency rose to 213–502s** now that Agent 4 actually runs (96–125s per adjudication) | High | Post-fix timings |
| W4 | **No dense/semantic retrieval** — keyword-only | High | `LIMITATIONS.md`; no-hybrid ablation blocked |
| W5 | **Abstracts and metadata only; no licensed full text** | High | `LIMITATIONS.md`; cannot be fixed by code |
| W6 | **ChemLLM-7B Q4_K_M is too weak for its role** — invalid JSON, repeated queries, truncation; Python gap-fill carries most retrieval | High | Observed in every live run |
| W7 | **Latency 117–760s per query** | High | Measured; competitors are interactive |
| W8 | **No expert-validated accuracy; `NOT_EVALUABLE`** | High | `LIMITATIONS.md`; 12-query scaffold, no annotations |
| W9 | **RS weights are unvalidated** — no evidence an RS of 72 is scientifically meaningful | Medium | Rubric is internally consistent only |
| W10 | **Judge model (llama3.2:3b) frequently emits invalid output**, falling back to deterministic scoring and withholding approval | Medium | Observed repeatedly |
| W11 | **No API, no MCP server, no integrations, no collaboration, no mobile** | Medium | Competitors all have several |
| W12 | **Single-user Streamlit app** | Medium | vs. mature product suites |
| W13 | **Routing sends simple factual lookups to the full 5-agent pipeline** — "molecular formula of metformin" took 117s and abstained | Medium | Q3, 2026-12-27 |
| W14 | **Narrow corpus inventory (paracetamol-focused)** | Medium | `LIMITATIONS.md` |
| W15 | **Uncommitted working tree with unreleased changes** | Low | `git status` at analysis time |

---

## OPPORTUNITIES (external, positive)

| # | Opportunity | Basis |
|---|---|---|
| O1 | **The chemistry gap is completely unoccupied.** None of the six integrates compound identity, structure or drug labels. A medicinal chemist asking a modification question is served by nobody. | Verified across all six official sources |
| O2 | **Privacy-constrained pharma R&D.** Competitors are all cloud. Teams barred from sending proprietary hypotheses to a vendor currently have no option at all. | All six are SaaS `[OFFICIAL]` |
| O3 | **Regulatory/GxP auditability demand.** Reproducible, hash-verified run records map directly onto validation requirements that cloud black boxes cannot satisfy. | No competitor exposes internals |
| O4 | **Nobody has independently validated accuracy.** Publishing a small, expert-labelled benchmark with honest numbers would make COSIN the first credible evidence provider in the category. | No independent validation found for any of the six |
| O5 | **Open-source positioning.** Semantic Scholar shows the credibility value of open artefacts; COSIN could release its rubric, audits and benchmark as a standard. | Ai2 precedent `[OFFICIAL]` |
| O6 | **Semantic Scholar's free API** (214M papers, bulk datasets, SPECTER2 embeddings) is directly consumable and would immediately widen COSIN's corpus and enable semantic retrieval. | `[OFFICIAL]` rate limits and datasets documented |
| O7 | **Better local models exist.** Swapping ChemLLM-7B Q4_K_M for a stronger local model addresses W6 without surrendering S5. | Architecture is model-agnostic via `.env` |
| O8 | **Competitor opacity is a marketing opening.** Four of six publish no architecture; COSIN can compete on verifiability rather than scale. | Verified |

---

## THREATS (external, negative)

| # | Threat | Severity |
|---|---|---|
| T1 | **Content moats are closing.** OpenEvidence holds NEJM/JAMA/Nature/Cochrane; Scite holds 44+ publishers and 50M+ full-text sources; Consensus is adding BMJ. COSIN cannot legally match any of this. | **High** |
| T2 | **Scale gap is unbridgeable solo.** 400M-work corpora and 1.6B classified citation statements are the product of years and capital. | **High** |
| T3 | **Frontier models improve faster than local ones.** The capability gap between a quantized 7B model and a hosted frontier model is widening, not narrowing. | **High** |
| T4 | **Incumbents could add chemistry cheaply.** PubChem and DailyMed are free public APIs; COSIN's chief differentiator is a weekend of engineering for a funded competitor. | **High** |
| T5 | **Abstention is commercially fatal if it does not narrow.** Users will choose an imperfect answer over a principled refusal. | **High** |
| T6 | **Provider dependency.** Rate limits, outages or API changes at PubMed/Europe PMC/PubChem degrade COSIN directly; competitors cache their own corpora. | Medium |
| T7 | **Liability.** A drug-research tool producing a wrong conclusion carries risk no disclaimer fully removes. | Medium |
| T8 | **Elicit already owns the pharma relationship** it claims (8 of top 20), and is shipping agents and routines into that account base. | Medium |

---

## Strategic cross-reading

**S × O — where to press (in order)**
1. S1 + S5 + O1 + O2: *local, chemistry-aware, private hypothesis evaluation* — the only quadrant nobody occupies.
2. S3 + S6 + O3: *auditable scoring for regulated environments*.
3. S2 + O4: *publish the verification mechanism with an honest expert-labelled benchmark*.

**W × T — what will kill it (in order)**
1. ~~**W1/W2/W3 × T5** — universal abstention meeting user impatience.~~ **Resolved 2026-12-27.** The residual risk is W1b/W2b: answers now exist but are extractive and slow.
2. W4/W5 × T1/T2 — weak retrieval against widening content moats.
3. W6 × T3 — a weak local model against accelerating frontier capability.
4. S1 × T4 — the chemistry differentiator is cheap to copy; the window is open now and will not stay open.

**The single sentence.** COSIN's architecture is more rigorous than anything its competitors publish and its unique data position is real but easy to copy; the three defects that stopped it producing any answer have now been fixed, so the binding constraints are retrieval quality, latency and unvalidated accuracy.
