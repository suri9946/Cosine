# Competitor profiles

**Prepared:** 2026-12-27
**All web sources accessed:** 2026-12-27
**Evidence policy:** every statement below is marked `[OFFICIAL]` (taken from the vendor's own website or documentation), `[SECONDARY]` (library guide, trade press or review site) or `[NOT DOCUMENTED]` (the information could not be found in public sources). Nothing in this document is inferred from the author's prior knowledge of these products. Vendor performance figures are reported as vendor claims, never as independently verified measurements.

**Fetch failures encountered (recorded for honesty):** `elicit.com/faq` returned HTTP 403; `support.elicit.com/.../what-is-elicit` returned HTTP 404; `consensus.app/home/pricing/` returned HTTP 404; `openevidence.com/` returned HTTP 403 and `openevidence.com/faq` returned HTTP 404; `scispace.com/deep-review` and `scispace.com/data-sources` returned HTTP 404; the Scite help article failed with a TLS error. Statements that would have depended on those pages are marked `[NOT DOCUMENTED]`.

---

## 1. Elicit (elicit.com)

| Attribute | Finding |
|---|---|
| Primary purpose | `[OFFICIAL]` Positions itself as "AI for research & strategy" and describes "agent swarms for scientific research". Product pillars named on the home page: Agents, Evidence Bases, Decision Engines. |
| Target users | `[OFFICIAL]` Pharma, medical devices, consumer goods, philanthropy/public sector, academia. Claims 8.9M researchers and 8 of the top 20 pharma companies as users. |
| Corpus | `[OFFICIAL]` "more than 138 million papers" (pricing page). A clinical-trials feature searches "over 545,000 studies" on ClinicalTrials.gov. `[SECONDARY]` A UBC library guide states Elicit is powered by Semantic Scholar. |
| Models | `[OFFICIAL]` "dozens of models and agents in production". No model is named. `[NOT DOCUMENTED]` Which LLMs, which vendors. |
| Architecture | `[NOT DOCUMENTED]` Beyond the words "agents work together", no retrieval, ranking or infrastructure design is published. |
| Key features | `[OFFICIAL]` Systematic Review workflow (gather → screening criteria → screening → extraction criteria → extraction), extraction tables (20–40 columns by tier), Reports, Routines, Paper Search, Library, Mechanisms of Action, target prioritization. CSV export. Re-runnable steps for "living reviews". |
| Evidence retrieval | `[OFFICIAL]` Semantic search over the corpus, plus import of external keyword-search results; up to 500 papers added automatically to a review. |
| Citation verification | `[OFFICIAL]` "always provides supporting quotes from the paper and an explanation"; states it spends extra compute making answers easy to check. This is **grounding with human-checkable quotes**, not independent re-verification of a claim against a second retrieval pass. |
| Scientific reasoning | `[OFFICIAL]` Screening decisions with exclusion reasons; extraction of structured fields. `[NOT DOCUMENTED]` No published adjudication, contradiction-detection or abstention mechanism. |
| Vendor-claimed accuracy | `[OFFICIAL, VENDOR-REPORTED]` 99.5% full-text screening sensitivity; 76.6% on "BioDecisionBench" ("highest of all systems tested"); 70.8% recall@200 on 5,486 BioASQ questions. `[SECONDARY]` Blog figures of 95% search recall / 97% abstract screening / 99% full-text screening / 96% extraction across 994 Cochrane reviews. None independently verified in this analysis. |
| Deployment | `[OFFICIAL]` Cloud SaaS. Enterprise offers "custom deployments (e.g. single-tenancy)". API access on Pro and above. `[NOT DOCUMENTED]` Offline/air-gapped operation; open source. |
| Pricing | `[OFFICIAL]` Basic free; Pro $49/user/month (billed $588/yr); Scale $229/user/month; Enterprise custom. |
| Chemistry / drug data | `[NOT DOCUMENTED]` No compound database, structure handling or drug-label integration is described. Pharma use cases are literature-level (target prioritization, mechanisms of action). |

**Assessment.** The most directly comparable competitor for *workflow* rigour. Elicit has invested in PRISMA-auditable systematic review and publishes the most specific accuracy claims of any vendor surveyed. Its weakness relative to COSIN's design intent is that it is a literature-screening and extraction engine: it does not model chemical identity, does not verify claims through an independent second retrieval agent, and does not adjudicate or abstain.

---

## 2. Consensus (consensus.app)

| Attribute | Finding |
|---|---|
| Primary purpose | `[OFFICIAL]` "AI research workspace helping the world find, understand, and create good science"; "an AI-native alternative to Google Scholar". Explicitly "a search engine, not a chatbot". |
| Target users | `[OFFICIAL]` Researchers, students, clinicians. Claims 10M+ users, 12,500+ institutions. |
| Corpus | `[OFFICIAL]` "400M scholarly works", sourced from Semantic Scholar, OpenAlex and its own web crawl; claims coverage of "the entirety of PubMed". Note: the same page elsewhere says "our entire 200-million-paper corpus" — an unresolved internal inconsistency. `[OFFICIAL]` BMJ partnership (81 journals) announced as forthcoming. |
| Models | `[OFFICIAL]` Commercial models "(like OpenAI)" for summarization; "fine-tuned open-source models" for domain features such as the Consensus Meter; unnamed "checker models" verify relevance. |
| Architecture | `[OFFICIAL]` **The most transparent pipeline of any competitor surveyed:** (1) hybrid retrieval over titles/abstracts — embeddings + BM25; (2) top 1,500 papers re-ranked by blending relevance with recency, citation count and journal reputation; (3) top 20 re-ranked by a larger model, then summarized. |
| Evidence retrieval | `[OFFICIAL]` Hybrid dense + sparse, with quality-weighted re-ranking. Filters for publication date, study type, sample size, journal quartile. |
| Citation verification | `[OFFICIAL]` "Every response includes citations"; "Every paper we cite is guaranteed to be real"; AI is used only after retrieval. Explicitly concedes that misreading a paper remains possible. |
| Scientific reasoning | `[OFFICIAL]` **Consensus Meter** aggregates yes/possibly/no conclusions across papers — the closest competitor analogue to an evidence-direction verdict. |
| Abstention | `[OFFICIAL]` "If we cannot find any relevant information to your query, we will tell you." A stated refusal behaviour, though no mechanism is documented. |
| Vendor-claimed accuracy | `[NOT DOCUMENTED]` No benchmark or accuracy figure on the pages read. Usage metrics only. |
| Deployment | `[OFFICIAL]` Cloud SaaS; public API and an MCP server. `[NOT DOCUMENTED]` Self-hosting, offline, open source. |
| Chemistry / drug data | `[NOT DOCUMENTED]` Drug questions are answered from literature only; no compound or drug-label database. |

**Assessment.** The strongest competitor on *retrieval engineering transparency* and the only one that publishes a concrete ranking pipeline. Its Consensus Meter is a statistical aggregation of paper conclusions, not a claim-level adjudication: it counts what papers conclude rather than verifying whether a specific generated claim is supported by a specific passage.

---

## 3. Scite (scite.ai)

| Attribute | Finding |
|---|---|
| Primary purpose | `[OFFICIAL]` Discovering and evaluating literature via **Smart Citations**, showing whether studies support or contradict a claim. Part of Research Solutions. |
| Target users | `[OFFICIAL]` Researchers, students, academics; universities and enterprises; a publisher-facing offering. |
| Corpus | `[OFFICIAL]` Figures vary by page: 323M+ full-text articles indexed, 300M+ scholarly sources, 1.6B+ citation statements (features page states 1.7B+ Smart Citations), 50M+ full-text sources, 44+ publisher partners. User count stated as both 2M and 3M+ on different pages. |
| Models | `[OFFICIAL]` "our deep learning model" classifies citation statements. `[NOT DOCUMENTED]` Model family, size, training data; the Assistant's underlying LLM is not named. |
| Architecture | `[OFFICIAL]` Partially documented: ingest full-text PDFs/XML via publisher agreements → extract citation statements (the in-text sentence) → classify intent with a deep-learning model into supporting / contrasting / mentioning. `[SECONDARY]` The 2021 bioRxiv paper describes this pipeline in detail. |
| Evidence retrieval | `[OFFICIAL]` Search matches **citation statements extracted from full text**, not just titles/abstracts — a genuine differentiator. Citation chaining; filters by section, type, journal. |
| Citation verification | `[OFFICIAL]` This is Scite's core product: every citation is classified by stance with the supporting sentence shown. "Every answer is grounded in real papers, never generated or hallucinated"; every claim links to the specific sentence in the specific paper. |
| Counter-evidence | `[OFFICIAL]` **The only competitor with a first-class contradiction primitive**: "contrasting" citations are indexed at scale and alertable. Reference Check flags retractions, editorial notices and contrasting findings in an uploaded manuscript. |
| Abstention | `[NOT DOCUMENTED]` No refusal or abstention policy stated. |
| Vendor-claimed accuracy | `[NOT DOCUMENTED]` No benchmark figures on any page read — notable, since classification accuracy is the core value claim. |
| Deployment | `[OFFICIAL]` Cloud SaaS; REST API (Pro and above), MCP server, Zotero plugin (GitHub), browser extension. `[NOT DOCUMENTED]` Self-hosting, offline, open-source core. |
| Pricing | `[OFFICIAL]` Basic $12/mo billed yearly; Pro $40/mo; Enterprise custom. |
| Chemistry / drug data | `[OFFICIAL]` Enterprise includes regulatory/safety datasets (FAERS, MAUDE, 510(k)); Pro includes patent, clinical trial and grant datasets. `[NOT DOCUMENTED]` Compound/structure data; drug labels. |

**Assessment.** Scite is the closest competitor to COSIN's *counter-evidence* ambition and does it at a scale COSIN cannot approach (1.6B+ classified citation statements vs. COSIN's per-run live searches). The critical distinction: Scite classifies how **published papers cite each other**; it does not verify an **AI-generated claim** against sources. The two mechanisms answer different questions.

---

## 4. SciSpace (scispace.com, PubGenius Inc.)

| Attribute | Finding |
|---|---|
| Primary purpose | `[OFFICIAL]` "The AI Platform for Scientific Research" — an end-to-end toolkit spanning discovery, reading, extraction, review and writing. |
| Target users | `[OFFICIAL]` Claims 11 million+ researchers; enterprise and university customers. |
| Corpus | `[OFFICIAL]` Pricing page names Google Scholar, PubMed and arXiv as paper sources on paid tiers. `[SECONDARY]` Third-party reviews cite 280M+ articles and Semantic Scholar as the search base; not confirmed on an official page (the data-sources page 404s). |
| Models | `[OFFICIAL]` Tiered internal model names only — "Lite", "Pro", "Expert", "Max Thinking". No underlying model is identified. |
| Architecture | `[NOT DOCUMENTED]` No public architecture documentation. |
| Key features | `[OFFICIAL]` SciSpace Agent, **Biomedical Agent**, Literature Review, Chat with PDF, Extract Data, Find Topics, AI Writer, Paraphraser, Citation Generator, AI Detector, AI Humanizer, RRL Finder, Plagiarism Checker, Deep Research, Systematic Research (SLR), Diagrams, Presentation, up to 16 parallel agent chats. |
| Citation verification | `[OFFICIAL]` "Citation-verified reports" is listed as an Advanced-tier feature. `[NOT DOCUMENTED]` What verification means mechanically. |
| Abstention | `[NOT DOCUMENTED]` |
| Vendor-claimed accuracy | `[NOT DOCUMENTED]` For the research tools. The AI Detector page claims it outperforms GPTZero, ZeroGPT and Grammarly, with no figures shown. |
| Deployment | `[OFFICIAL]` Cloud SaaS; API and Enterprise tiers exist. `[NOT DOCUMENTED]` Self-hosting, offline, open source. |
| Pricing | `[OFFICIAL]` Premium ₹700/mo billed annually; Advanced ₹5,000/mo; Max ₹13,500/mo; Enterprise custom. |
| Chemistry / drug data | `[OFFICIAL]` A "Biomedical Agent" exists. `[NOT DOCUMENTED]` Compound databases, structure handling, drug labels. |

**Assessment.** The broadest feature surface of any competitor and the weakest public evidence about scientific rigour. SciSpace competes on workflow breadth and price, not on verification depth. Its writing-assistance and AI-detection tools indicate a student/author market rather than a regulated-research market.

---

## 5. OpenEvidence (openevidence.com)

| Attribute | Finding |
|---|---|
| Primary purpose | `[OFFICIAL]` "An AI copilot for doctors that helps them make high-stakes decisions at the point of care"; "the leading medical information platform". |
| Target users | `[OFFICIAL]` Verified U.S. clinicians ("the most widely used medical AI among verified U.S. clinicians"). `[NOT DOCUMENTED]` Whether clinician verification is a hard access gate (the FAQ page 404s). |
| Corpus | `[OFFICIAL]` Named "Official AI Partner" licensing: **NEJM**, **JAMA and the JAMA Network specialty journals**, **Nature and Nature Portfolio**, **Cochrane Systematic Reviews** — including figures, tables, multimedia and full text. Official collaboration with **NCCN**, including NCCN Guidelines treatment algorithms. Society partners include AAP, ACC, ADA, AAFP, NORD, ACOG, AUA, AAO, ACEP. `[SECONDARY]` 35M+ peer-reviewed papers. |
| Models | `[NOT DOCUMENTED]` No model named on any accessible page. |
| Architecture | `[SECONDARY]` Described by third parties as retrieval-augmented generation restricted to a medical literature pool, with a proprietary relevance-based citation-labelling system. `[NOT DOCUMENTED]` Not confirmed on an official page. |
| Citation verification | `[SECONDARY]` Citation labelling per answer. `[NOT DOCUMENTED]` On official pages read. |
| Abstention | `[SECONDARY]` Reported policy of declining to answer when the literature does not settle a question. `[NOT DOCUMENTED]` Not confirmed officially. |
| Vendor-claimed accuracy | `[SECONDARY]` USMLE claims conflict across sources (one says a perfect score, another "over 90%"). Treated here as unverified. |
| Deployment | `[OFFICIAL]` Cloud SaaS; EHR integrations (Northwestern, NYU Langone), enterprise portal; HIPAA compliant and SOC 2 Type II certified. `[NOT DOCUMENTED]` Public API, self-hosting, offline. |
| Scale | `[OFFICIAL]` Claims 200M+ AI-powered clinical consultations. |
| Chemistry / drug data | `[OFFICIAL]` A drug-repurposing partnership with Every Cure; NCCN treatment algorithms. `[NOT DOCUMENTED]` Compound/structure data or drug labels. |

**Assessment.** The only competitor operating in a regulated, high-stakes clinical setting, and the one with the strongest **licensed-content moat** — full-text NEJM/JAMA/Nature/Cochrane access that COSIN cannot legally replicate from free APIs. Its weakness for research use is opacity: no published architecture, no public benchmark, no API.

---

## 6. Semantic Scholar (semanticscholar.org, Allen Institute for AI)

| Attribute | Finding |
|---|---|
| Primary purpose | `[OFFICIAL]` Free AI-driven search and discovery plus **open resources for the research community**. Non-profit (Ai2), launched 2015. |
| Target users | `[OFFICIAL]` Scholars, researchers, developers, librarians, publishers. No account needed to read papers. |
| Corpus | `[OFFICIAL]` "over 200 million academic papers" (about page); the API page states 214M papers, 2.49B citations, 79M authors — the two figures differ and neither is dated. 50+ publisher and society partners; sources include PubMed, arXiv, Springer Nature. |
| Models | `[OFFICIAL]` `gpt-3.5-turbo-16k` for "Ask This Paper"; ChatGPT for Semantic Reader term definitions; unnamed LLMs for topic pages; ML classifiers for field-of-study and influential citations; **SPECTER2 embeddings** published as a dataset. |
| Architecture | `[OFFICIAL]` Partially documented. "Ask This Paper" sends the paper's content plus the question to the model and then shows the closest matching text from the original paper. S2AND author-disambiguation algorithm and evaluation suite are open on GitHub. `[NOT DOCUMENTED]` The core search ranking function. |
| Citation verification | `[OFFICIAL]` Citation intent and "Highly Influential Citations" are computed. **Explicitly warns** that generated text "will not be free of errors" and lists factual inaccuracies as a known failure mode; tells users to verify generated text. |
| Abstention | `[NOT DOCUMENTED]` None. Ai2 states it does not endorse claims made within papers. |
| Deployment | `[OFFICIAL]` **Public API** (Academic Graph, Recommendations, Datasets); unauthenticated limit 1,000 req/s shared across all anonymous users, 1 req/s per API key; **monthly bulk datasets** for download; open code and datasets (S2ORC, S2AND, SPECTER2). |
| Chemistry / drug data | `[OFFICIAL]` Links SUPP.AI ("supplements, drugs, and interactions") as an external resource; not part of the core corpus. |

**Assessment.** Not a competitor to COSIN so much as **infrastructure that several competitors are built on** (Elicit, Consensus and reportedly SciSpace all draw on it). Its honesty about LLM error modes is the strongest of any vendor surveyed. For COSIN it is best understood as a potential upstream data source rather than a rival — and its absence from COSIN's connector set is a gap.

---

## Cross-cutting observations

1. **Nobody publishes an independently verified accuracy number.** Every performance figure found is vendor-reported. COSIN's `NOT_EVALUABLE` status for its own scientific accuracy is therefore not unusual — but COSIN also lacks the usage scale that gives competitors implicit credibility.
2. **Only two competitors document their pipeline** (Consensus end-to-end; Scite for citation classification). Four are effectively black boxes.
3. **Only Consensus states an explicit refusal behaviour**; only OpenEvidence is reported (secondarily) to refuse. Fail-closed abstention as an engineered, auditable property is not a competitive norm.
4. **None of the six integrates chemical compound data, structure handling or drug labels** into the evidence path. This is the clearest unoccupied space COSIN sits in.
5. **All six are cloud SaaS.** No competitor offers local/offline execution. Confidential pharma queries must leave the user's machine.
