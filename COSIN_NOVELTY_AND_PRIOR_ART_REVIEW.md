# COSIN — Research Novelty & Prior-Art Review

**Date:** 2026-12-04  
**Scope:** Architectural and methodological comparison of COSIN v3.0 against published biomedical multi-agent, RAG, and KG-RAG literature and patent families.  
**Disclaimer:** This review compares published scientific methods and architectural functions. It does **not** constitute legal advice, a formal patentability opinion, or a freedom-to-operate (FTO) clearance.

---

## 1. Systems & Literature Compared

| System / Family | Core Method | Primary Focus | Key Difference vs. COSIN v3.0 |
|---|---|---|---|
| **BioDisco** | Multi-agent biomedical discovery framework using LLM agents for hypothesis generation and literature exploration. | General biomedical hypothesis discovery. | COSIN preserves the researcher's original hypothesis verbatim rather than substituting AI-generated hypotheses, and enforces deterministic rule-based routing (Workflow A vs. B). |
| **MedRAGChecker** | Claim-level verification and hallucination checking over medical RAG outputs using decomposed atomic claims against retrieved passages. | Post-hoc factuality checking of medical answers. | COSIN pairs claim-level verification with **Evidence-Gap-Driven KG Fallback** and **experimental context/endpoint matching**, separating direct experimental vs. indirect mechanistic evidence. |
| **CIBER** | Citation-backed biomedical evidence retrieval and structured claim verification. | Evidence-bound biomedical QA. | COSIN adds a dual-workflow router (fast factual/chemical lookup with RDKit/PubChem without LLMs vs. full 4-stage investigation) and independent Agent 3 counter-evidence search. |
| **DruGagent** | Agentic drug-discovery/repurposing orchestration integrating chemical tools and biomedical databases. | Drug repurposing & compound property reasoning. | COSIN is structured as a fail-closed hypothesis-investigation and regulatory/literature verification platform (PubChem + DailyMed + PubMed + Europe PMC + FDA IID) rather than a de novo drug-generation engine. |
| **Drug–Drug Interaction (DDI) & KG-RAG Systems** (e.g., BioKG / PrimeKG / GraphRAG variants) | Pre-built static biomedical knowledge graphs traversed for DDI prediction or multi-hop QA. | Static graph embedding or link prediction. | COSIN uses **Direct-Evidence-First Retrieval** followed by **on-demand, source-provenance-locked NetworkX KG fallback** only when an Evidence-Gap Controller detects missing coverage—and explicitly forbids treating co-occurrence or graph paths as proof of combination efficacy. |
| **Related Patent Families** (Automated literature-based hypothesis verification, multi-stage RAG factuality scoring, biomedical KG query expansion) | Pipelines combining query decomposition, external database lookup, and LLM scoring. | Commercial search, clinical decision support, or automated fact-checking. | Specific patent claims in clinical decision support and graph-guided query expansion overlap conceptually with multi-stage RAG; formal legal FTO analysis would be required before any commercial filing. |

---

## 2. Methodological Comparison Across COSIN's 6 Core Functions

1. **Direct-Evidence-First Retrieval:** Searching exact combination/modification/formulation hypotheses before expanding to individual compounds or pathways avoids prematurely diluting results with indirect graph hops. Most KG-RAG systems invert this (starting with graph traversal).
2. **Evidence-Gap-Driven KG Fallback:** Triggering NetworkX traversal *only* when an explicit coverage controller identifies missing compounds, endpoints, or mechanisms—and feeding discovered targets/pathways back into targeted PubMed/Europe PMC queries—combines precision with recall.
3. **Knowledge-Graph Provenance Discipline:** Requiring every edge to carry `source_id`, `source_url`, `experimental_model`, `species`, `evidence_type`, and `verification_status` prevents co-occurrence leakage into causal claims.
4. **Independent Claim & Counter-Evidence Verification (Agent 3):** Re-querying PubMed and Europe PMC independently of Agent 1's retrieval package—specifically including counter-evidence queries—mitigates confirmation bias from single-pass RAG.
5. **Experimental Context & Endpoint Matching:** Preserving dose, exposure, route, species, duration, and biological endpoint prevents overgeneralizing *in vitro* or single-species findings to human clinical claims.
6. **Direct vs. Indirect Evidence Separation & Non-Probabilistic Scoring:** Explicitly separating direct experimental studies from indirect mechanistic evidence and presenting EVS/ARS as operational quality indicators (never truth probabilities) aligns with scientific reporting standards.

---

## 3. Overlap vs. Defensible Research Contribution

- **Clear Overlap with Prior Art:** Multi-agent RAG, atomic claim decomposition, PubMed/PubChem tool calling, RDKit structure rendering, and NetworkX biomedical graph traversal are well-established techniques individually.
- **Defensible Research Contribution (Subject to Benchmark Validation in Part 10):** The integrated **fail-closed scientific investigation architecture** combining (a) deterministic Workflow A/B routing, (b) Direct-Evidence-First retrieval with an explicit **Evidence-Gap Controller** triggering provenance-locked KG fallback, (c) independent counter-evidence verification (Agent 3), and (d) experimental-context-aware adjudication (Agent 4) with ablation studies demonstrating measurable gains over No-RAG, flat RAG, and no-KG baselines.
