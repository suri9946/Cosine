# Competitive strengths and weaknesses

**Prepared:** 2026-12-27 · **Competitor sources accessed:** 2026-12-27

Competitor claims are marked `[OFFICIAL]`, `[SECONDARY]` or `[NOT DOCUMENTED]`. COSIN statements are based on reading the source tree and on live evaluation runs executed on 2026-12-27 (see `COMPETITIVE_ANALYSIS_REPORT.md` for the run data).

---

## 1. Elicit

**Strengths**
- The most rigorous published *workflow* discipline: PRISMA-aligned systematic review with screening criteria, exclusion reasons and supporting quotes `[OFFICIAL]`.
- The only competitor publishing specific, named benchmark results (BioDecisionBench 76.6%, BioASQ recall@200 70.8%, 99.5% full-text screening sensitivity) `[OFFICIAL, VENDOR-REPORTED]`.
- Deep pharma penetration claimed (8 of top 20 pharma) `[OFFICIAL]` — the segment COSIN targets.
- Structured extraction into tables with 20–40 columns, CSV export, re-runnable "living reviews" `[OFFICIAL]`.
- API access and enterprise single-tenancy deployment `[OFFICIAL]`.

**Weaknesses**
- No published architecture; "agent swarms" and "dozens of models" are marketing terms, not design documentation `[NOT DOCUMENTED]`.
- No chemical, compound-structure or drug-label data `[NOT DOCUMENTED]` — a drug is just a token in a paper.
- No independent verification agent: grounding means showing quotes for a human to check, not machine re-verification.
- No documented abstention policy.
- Cost scales per seat ($49–$229/user/month) `[OFFICIAL]`.
- All queries leave the customer's environment.

---

## 2. Consensus

**Strengths**
- **The clearest published retrieval architecture of the group** `[OFFICIAL]`: embeddings + BM25 hybrid, 1,500-paper quality re-rank (recency, citations, journal reputation), final 20-paper model re-rank.
- Largest stated corpus (400M works) with explicit source attribution to Semantic Scholar, OpenAlex and its own crawl `[OFFICIAL]`.
- The Consensus Meter is a genuinely useful evidence-direction aggregate and the nearest competitor analogue to a verdict `[OFFICIAL]`.
- Unusually candid hallucination taxonomy; states that fabricated sources are impossible but misreading remains possible `[OFFICIAL]`.
- States it will tell the user when nothing relevant is found `[OFFICIAL]` — a declared abstention behaviour.
- Public API **and** MCP server `[OFFICIAL]`.

**Weaknesses**
- Internal inconsistency in its own published corpus size (400M vs. 200M on the same page) `[OFFICIAL]` — a small but real credibility issue.
- No accuracy or benchmark figures published at all `[NOT DOCUMENTED]`.
- The Consensus Meter counts paper conclusions; it does not verify that a generated sentence is supported by a specific passage.
- No chemistry, compound or drug-label data `[NOT DOCUMENTED]`.
- Abstention is a stated behaviour, not a documented, enforceable gate.

---

## 3. Scite

**Strengths**
- **An asset no one else has: 1.6B+ citation statements classified as supporting / contrasting / mentioning** `[OFFICIAL]`, built on 50M+ full-text sources including paywalled content from 44+ publishers.
- Searches *inside* full text at the citation-statement level, not just titles and abstracts `[OFFICIAL]`.
- Contradiction is a first-class, alertable primitive — Reference Check surfaces retractions, editorial notices and contrasting findings in an uploaded manuscript `[OFFICIAL]`.
- Unambiguous grounding claim: every answer links to the specific sentence in the specific paper `[OFFICIAL]`.
- Lowest entry price of the commercial set ($12/month) `[OFFICIAL]`; API, MCP and Zotero integrations.
- A published method paper describing the classification pipeline `[SECONDARY]`.

**Weaknesses**
- **No accuracy figures anywhere** `[NOT DOCUMENTED]`, despite classification accuracy being the entire value proposition. The deep-learning model is unnamed and unquantified.
- Internally inconsistent statistics across its own pages (1.6B vs 1.7B citations; 2M vs 3M users; "44+ publishers" vs "Wiley, SAGE and 42+ more") `[OFFICIAL]`.
- Verifies how *papers* cite each other — it cannot verify an AI-generated claim.
- No abstention policy `[NOT DOCUMENTED]`.
- No compound, structure or drug-label data; regulatory datasets (FAERS/MAUDE/510(k)) are Enterprise-only and are safety-signal data, not label or chemistry data.

---

## 4. SciSpace

**Strengths**
- The broadest feature surface surveyed: agents, literature review, SLR, Chat with PDF, data extraction, diagrams, slides, writing, citation generation, AI detection `[OFFICIAL]`.
- A dedicated **Biomedical Agent** `[OFFICIAL]`.
- Aggressive pricing (₹700/month Premium) `[OFFICIAL]` and a claimed 11M+ researchers.
- Up to 16 parallel agent chats; "citation-verified reports" at Advanced tier `[OFFICIAL]`.

**Weaknesses**
- **The weakest public evidence of scientific rigour of the six.** No architecture, no benchmarks, no verification mechanics `[NOT DOCUMENTED]`; its documented pages 404 or block automated access.
- Model tiers are named "Lite / Pro / Expert / Max Thinking" with no disclosure of what they are `[OFFICIAL]` — opaque by design.
- Includes an AI Humanizer and AI Detector, which signal an assignment-writing market rather than a regulated-research one.
- No chemistry, compound or drug-label data `[NOT DOCUMENTED]`.
- No abstention `[NOT DOCUMENTED]`.

---

## 5. OpenEvidence

**Strengths**
- **The strongest content moat in the industry** `[OFFICIAL]`: official AI partnerships giving full text of NEJM, the JAMA Network, Nature Portfolio and Cochrane, plus NCCN guideline algorithms. COSIN cannot legally replicate any of this.
- Embedded where the decision happens: EHR integrations (Northwestern, NYU Langone) and point-of-care use `[OFFICIAL]`.
- Enormous real-world usage: 200M+ clinical consultations claimed `[OFFICIAL]`.
- HIPAA compliant and SOC 2 Type II certified `[OFFICIAL]` — the only competitor with stated compliance certification.
- Reported to decline questions the literature does not settle `[SECONDARY]`.

**Weaknesses**
- **Total architectural opacity** `[NOT DOCUMENTED]`: no model named, no retrieval design, no benchmark on any accessible official page; its homepage and FAQ block automated inspection.
- Conflicting third-party accuracy claims (perfect USMLE vs. 90%+) that cannot be reconciled `[SECONDARY]`.
- Audience-restricted to clinicians; not a drug-discovery or chemistry research tool.
- No public API `[NOT DOCUMENTED]`; no self-hosting.
- No compound or chemical-structure capability `[NOT DOCUMENTED]`.

---

## 6. Semantic Scholar

**Strengths**
- Free, non-profit, and **open**: S2ORC, S2AND and SPECTER2 released publicly; monthly bulk datasets `[OFFICIAL]`.
- A genuine public API with documented rate limits (1,000 req/s shared anonymous; 1 req/s per key) `[OFFICIAL]`.
- 200–214M papers, 2.49B citations, 50+ publisher partners `[OFFICIAL]`.
- **The most honest disclosure of any vendor**: states plainly that generated text "will not be free of errors", lists factual inaccuracy as a known failure mode, and tells users to verify `[OFFICIAL]`.

**Weaknesses**
- Not a reasoning or synthesis product: "Ask This Paper" is single-paper, experimental, English-only and limited to a subset of papers `[OFFICIAL]`.
- Uses `gpt-3.5-turbo-16k` for that feature `[OFFICIAL]` — notably dated.
- No verification, no adjudication, no abstention `[NOT DOCUMENTED]`.
- TLDRs limited to computer science and biomedicine; topic pages to computer science `[OFFICIAL]`.
- No chemistry or drug-label integration (SUPP.AI is an external link) `[OFFICIAL]`.

---

## 7. COSIN

**Strengths — verified in code and in live runs**

1. **Chemical + regulatory integration no competitor has.** PubChem identity and properties, DailyMed labels and FDA IID excipients sit in the same evidence path as the literature. All six competitors treat a drug as a string.
2. **Independent claim verification by a separate agent.** Agent 3 re-retrieves per claim and deterministically re-checks whether the claim's wording actually appears in the Agent 1 records it cites. Unique in this comparison.
3. **Deterministic, versioned scoring that is reproducible from a stored run.** RS with seven weighted components, DS with a published formula, per-claim EVS/ARS, and a mandatory seven-item evidence audit. No competitor publishes anything equivalent.
4. **Fail-closed abstention enforced in Python, not prompted.** The model cannot talk its way to approval. Missing verification, incomplete audit or contradicted claims block approval.
5. **Full local execution.** No query text reaches any LLM provider — unique among all six, every one of which is cloud SaaS.
6. **Auditability and reproducibility.** `cosin.research-run.v1` audits (186 stored), SHA-256-frozen evidence packages re-verified after Agents 1, 2 and 4, a versioned ablation matrix with blocked variants justified, and evidence snapshots for offline replay.
7. **Deterministic query understanding with span traceability.** Every extracted entity carries character offsets into the user's original text; Agent 0 makes no model call and no network call, so it cannot hallucinate a compound.
8. **Compound isolation.** Study compounds cannot be promoted into the requested-compound set — a specific, tested guard against evidence drift that no competitor documents.
9. **Honest self-documentation.** `LIMITATIONS.md` states the system's own weaknesses more frankly than any vendor page surveyed.

**Weaknesses — verified, not hypothesised**

1. **It produced no usable answer at all until fixed mid-analysis.** In the first 2026-12-27 evaluation every query ended in `ABSTAIN` with `RS/DS/EVS/ARS = None` and Agent 4 never ran. After three defect fixes the same battery produced three fully scored assessments and three correct refusals. The residual weakness is that the accepted claims are **verbatim extractions**, not model reasoning — ChemLLM contributed no usable claim of its own in any scored run.
2. **No dense/semantic retrieval.** Recorded in `LIMITATIONS.md`; the no-hybrid ablation is blocked because the component does not exist. Consensus has had hybrid retrieval plus quality re-ranking in production for years.
3. **Abstracts and metadata only; no licensed full text.** Scite reads 50M+ full-text sources; OpenEvidence has NEJM/JAMA/Nature/Cochrane. COSIN cannot read a methods or results section that PubMed does not expose.
4. **Latency of 2–13 minutes per query** (117–760s observed) against interactive competitors.
5. **A quantized 7B local model** doing work that competitors give to frontier models. ChemLLM-7B repeatedly produced invalid JSON, looped on duplicate queries and drove only a minority of searches.
6. **No expert-validated accuracy.** Scientific decision quality is `NOT_EVALUABLE`. The RS weights are unvalidated — an RS of 72 has no established scientific meaning.
7. **No API, no MCP server, no integrations**, no reference-manager export, no collaboration, no mobile access.
8. **Single-user Streamlit app** versus mature product suites.
9. **Corpus narrowness.** `LIMITATIONS.md` records a paracetamol-focused inventory; the benchmark is a 12-query scaffold with no expert annotations.

---

## 8. Head-to-head summary

| Dimension | Leader | COSIN's position |
|---|---|---|
| Corpus scale | Consensus (400M) | Not competitive — live API only |
| Full-text access | Scite / OpenEvidence | Not competitive — abstracts only |
| Retrieval quality | Consensus | Behind — no semantic retrieval |
| Contradiction at scale | Scite | Behind on scale, ahead on per-hypothesis targeting |
| Workflow rigour | Elicit | Behind on product maturity, ahead on enforcement |
| Clinical authority | OpenEvidence | Not competing in that market |
| Openness | Semantic Scholar | Comparable in spirit |
| Chemical + regulatory data | **COSIN** | **Uncontested** |
| Independent claim verification | **COSIN** | **Uncontested** |
| Deterministic reproducible scoring | **COSIN** | **Uncontested** |
| Local/private execution | **COSIN** | **Uncontested** |
| Auditability | **COSIN** | **Uncontested** |
| **Producing an answer at all** | **All six** | **Last — this is the decisive gap** |
