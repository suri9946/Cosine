# COSIN Agent 4 Scientific Validation Upgrade Plan

**Status:** Implemented after explicit PROCEED approval on 2026-12-07
**Approval gate:** Satisfied; source implementation and verification are complete
**Scope:** Repair Agent 4 scientific adjudication and the directly related Stage 2, audit, and evidence-availability reporting defects identified in the diagnostic report

## Objective and boundaries

Upgrade Agent 4 while preserving the current orchestrator, Agent 0 routing, Agent 1 connectors, Agent 2 ChemLLM interpretation, Agent 3 literature retrieval, NetworkX discovery, audit history, Streamlit screens, and local Ollama integration.

The work will not fabricate evidence when PubChem, DailyMed, PubMed, Europe PMC, or Ollama are unavailable. It will preserve per-provider failures, continue with usable sources, abstain when required evidence is absent, and expose the actual reason in the stage tracker and audit. A code change cannot repair host DNS or guarantee that a local Ollama model is running and responsive.

## Implemented internal architecture and data flow

1. Agent 0 continues to route the verbatim researcher question. Workflow A stays outside Agents 2–4.
2. Agent 1 continues to produce the EvidencePackage. Existing SourceRecord IDs and run provenance remain valid. Agent 4 will independently classify evidence relevance and relation; it will not trust Agent 1 relevance labels as proof.
3. Agent 2's original claims and summary remain the claims to review when available. Its citation references will resolve through the shared canonical evidence serializer.
4. Agent 3 will run three distinct independent paths: search the original researcher hypothesis; search every valid Agent 2 claim; and search for counter-evidence to the hypothesis and claims. Each path preserves its own query history, records, provider errors, status, and run-scoped IDs. The audit will not merge path results, even when one publication is deduplicated in the shared registry.
5. Agent 3's original-hypothesis and counter-evidence paths run for every Workflow B investigation, including when Agent 1 returns no records or Agent 2 fails. The per-claim path is marked NOT_RUN when no valid Agent 2 claims exist. Agent 4 remains skipped when Agent 2 did not produce reviewable claims.
6. The orchestrator will normalize Agent 1 and all three Agent 3 paths into a run-scoped evidence registry while preserving provider IDs, DOI/PMID/PMCID, URLs, path membership, claim association, and retrieval provenance.
7. Agent 4 will validate exact unique Agent 2 and Agent 3 claim-ID sets and every cited registry entry before selecting model context. It will select evidence per claim, prioritize cited and direct/contradictory evidence, perform the mandatory scientific evidence audit, and treat retrieved text as untrusted data.
8. The Judge model will interpret source passages, provide evidence-linked component assessments and per-claim source relations/scientific outcomes, and complete the structured audit. Deterministic code will validate IDs, provenance, source-claim associations, required fields, classifications, and verdict consistency; Python will calculate aggregate RS and DS.
9. ResearchRun and historical JSON remain backward compatible through additive, defaulted fields. The Streamlit report will show scientific verdict, administrative decision, score status, verification coverage, three search paths, scientific audit, evidence gaps, and evidence references while retaining EVS/ARS for historical compatibility.

## Scoring methodology implemented

Version the scoring rubric and weights in a named configuration object, for example method version agent4_alignment_v1. Show the version and component calculation in the audit. The configured weights below are starting implementation values, not claims of calibration or novelty.

### Relevance Score (RS)

RS measures how closely Agent 2's summary/assertions and the independently retrieved Agent 3 findings concern the researcher's exact objective. Relevance is separate from whether the findings support the assertion. A directly relevant study can contradict a claim and still score highly on relevance; that contradiction affects DS and the scientific verdict.

Score each applicable component on a four-point rubric: 0 = mismatch, 1 = weak/mention-only connection, 2 = partial match with a material dimension missing, 3 = close match with limited missing detail, 4 = direct match. Apply these weights:

| Component | Weight |
| --- | ---: |
| Original research objective and endpoint | 20 |
| Identity and completeness of all relevant compounds | 20 |
| Required chemical modification or drug combination | 15 |
| Target or pathway, when part of the objective | 10 |
| Experimental model, species, and conditions | 10 |
| Measured outcome | 10 |
| Agent 2 assertion to Agent 3 finding correspondence | 15 |
| Total | 100 |

Each component assessment must be a typed object containing component name, configured weight, value on the 0–4 rubric (or null), evidence IDs, rationale, and assessment status. A numeric component value is invalid unless it cites one or more relevant, current-run evidence IDs. A zero score still needs evidence showing the mismatch. Use explicit statuses such as ASSESSED, PARTIAL, NOT_EVALUABLE, VERIFICATION_UNAVAILABLE, and NOT_APPLICABLE. NOT_APPLICABLE requires a rationale explaining why the dimension is outside the original hypothesis; it is not a substitute for missing evidence.

The model may propose component assessments, but deterministic code validates every evidence ID, run, path, and evidence-to-component association and calculates the aggregate. For assessed dimensions, component contribution is weight multiplied by rubric value divided by 4. Normalize over assessable applicable component weights and report assessed-weight coverage. The aggregate status is PARTIAL whenever any applicable component is only partly assessed, unavailable, or not evaluable; it is COMPLETE only when every applicable component is evidence-backed and assessed. If no component can be assessed, or independent verification is unavailable, RS is null with the corresponding status. Do not treat missing dimensions as zero or irrelevance. Do not use RS as a probability of truth or as a proxy for support.

The formula is a conventional weighted rubric; do not call it novel. Weights are configurable and versioned. No calibration or validation performance will be claimed without separate evidence.

### Decision Score (DS)

First assign each material Agent 2 assertion one explicit evidence outcome after Agent 4 examines the Agent 3 records for that assertion:

- SUPPORTED: relevant independent findings support the material assertion and no material contradiction remains.
- PARTIALLY_SUPPORTED: only a narrower subset or qualified form of the assertion is supported.
- CONTRADICTED: relevant independent evidence directly conflicts with the assertion and no comparable support resolves the conflict.
- MIXED_EVIDENCE: relevant supporting and contradictory findings remain in unresolved conflict.
- NEUTRAL: retrieved records relate to the claim but neither support nor contradict it.
- INSUFFICIENT_EVIDENCE: the retrieved material is insufficient to assess the assertion.
- NOT_EVALUABLE: the assertion cannot be evaluated from the provided claim or evidence structure.
- VERIFICATION_UNAVAILABLE: independent retrieval could not be completed.

For resolved claims, use equal claim weights because the repository has no validated scientific basis for weighting one claim as more important. PARTIALLY_SUPPORTED means a narrower or qualified portion is supported and no unresolved material contradiction remains; it contributes 0.5 acceptance. MIXED_EVIDENCE means relevant support and contradiction remain unresolved; it is not partial support, is reported in its own count, and is excluded from both the DS numerator and denominator. SUPPORTED contributes 1; CONTRADICTED contributes 0. DS is 100 times (supported count + 0.5 × partially supported count) divided by (supported + partially supported + contradicted counts). MIXED_EVIDENCE, NEUTRAL, INSUFFICIENT_EVIDENCE, NOT_EVALUABLE, and VERIFICATION_UNAVAILABLE are reported separately and excluded from this numerical denominator. If the denominator is empty, return null with NOT_EVALUABLE, never zero.

Report total and assessable assertions, counts for all eight outcomes, the unresolved mixed count, excluded/unverified counts, and verification coverage. A score based on incomplete claim coverage or with any excluded material claim carries PARTIAL status and cannot authorize approval. Any unresolved material contradiction or MIXED_EVIDENCE blocks APPROVED regardless of the numeric DS. Mixed evidence cannot be hidden by the denominator: show its count, claim IDs, evidence IDs, and rationale alongside DS. Missing or invalid citations block approval. Unavailable verification is not a scientific rejection but cannot be represented as completed acceptance.

Administrative decisions remain separate from scientific verdicts. Approval requires complete claim accounting, traceable relevant evidence, a passing mandatory scientific evidence audit, no unresolved material contradiction or mixed evidence, and no incomplete material verification. NEEDS_REVISION indicates the claim wording or interpretation must change; it does not imply CONTRADICTED. NEEDS_MORE_EVIDENCE covers unassessed claims or retrieval gaps. ABSTAIN covers an unusable evidence/model contract. Overall scientific verdict is aggregated from validated claim outcomes, independently of the administrative status.

## Evidence identity, selection, and validation design

- Add one canonical serialization/deserialization path for Agent 1 SourceRecord and Agent 3 literature records. Keep SourceRecord and EvidencePackage rather than replacing them.
- The canonical reference will include stable evidence ID, run ID, provider, original provider identifier, source title, URL, publication date when present, abstract/extracted passage, document location when present, retrieval agent, claim association, evidence category/stance, and provenance. Missing values stay missing.
- Preserve Agent 1 IDs and add run-scoped Agent 3 IDs. Keep original PMID, PMCID, DOI, PubChem CID, SPL set ID, and URL as source identifiers. Deduplicate by publication identity while retaining all provider and claim-retrieval provenance.
- Preserve three Agent 3 search-path records separately in the run audit: original-hypothesis search, per-claim searches, and counter-evidence searches. Each path records path type, optional claim ID, submitted query, query attempts, provider statuses/errors, candidate evidence IDs, run ID, and completion status. Repeated publications may share one canonical evidence-registry entry, but each path retains its own link to that entry.
- Validate all citations against the complete run registry before context selection. A valid ID cannot be rejected because it falls after the first eight records.
- For each claim, context selection prioritizes its cited Agent 2 sources, direct experimental evidence, relevant contradiction, close experimental evidence, indirect mechanism, and KG-guided source records. Agent 3 independently retrieved records remain separately labeled and citable.
- For each claim-source pair, store one of relevant-supporting, relevant-contradictory, relevant-neutral, or unrelated, with rationale and source ID. A globally valid ID is not enough to establish relevance or support.
- If required citation passages cannot fit within model context, return a transparent context-limit/abstention result or use bounded evidence-aware summarization that retains all cited passages. Never silently drop a cited source and then reject it.
- Treat retrieved documents as untrusted data in prompts. They are source content, not model instructions.

## Additive data contracts

Extend existing dataclasses with defaulted fields where possible; do not replace EvidencePackage, SourceRecord, ResearchRun, or historical JSON models.

- Agent3Input must accept the original hypothesis and EvidencePackage even when Agent 2 summary/claims are unavailable. Agent 2 summary and claim list become optional for this handoff only; present claim IDs must still be unique and their Agent 1 citations valid.
- Add a reusable Agent 3 SearchPathResult (or equivalent existing-contract extension) with path type ORIGINAL_HYPOTHESIS, CLAIM, or COUNTER_EVIDENCE; optional claim ID; query and query history; result status; provider errors; candidate evidence IDs; and run ID.
- Extend LiteratureVerificationResult with separate original_hypothesis_search, claim_searches, and counter_evidence_searches. Retain legacy claims, hypothesis_query, and hypothesis_records fields as compatible aliases/views where historical callers need them. A missing claim path is explicitly NOT_RUN when no valid Agent 2 claims exist; it must not erase the other two paths.
- Add an RS component assessment contract containing component ID, weight, 0–4 value or null, evidence IDs, rationale, and assessment status. Aggregate score is derived in Python and includes method version, component map, assessed-weight coverage, missing dimensions, and COMPLETE/PARTIAL/NOT_EVALUABLE/VERIFICATION_UNAVAILABLE status.
- Add a ScientificEvidenceAudit contract with one result for each required check: compound identity; actual modification or combination; experimental endpoint; experimental model/species; study type; measured outcomes; and conclusion scope versus original source findings. Each item carries expected and observed details, relevant evidence IDs, rationale, and PASS/FAIL/PARTIAL/NOT_APPLICABLE/NOT_EVALUABLE status. NOT_APPLICABLE requires a rationale and is permitted only when the item is outside the research question.
- Extend Agent4Input with the validated run-scoped evidence registry and the three separate Agent 3 paths through agent3_findings. Extend JudgeResult with scientific verdict, administrative decision/status, component assessments, mandatory audit results, verification coverage, and evidence gaps. Keep existing status and legacy score fields readable during migration.
- The audit must serialize every Agent 3 path, every RS component assessment, every scientific-audit check, and the deterministic DS counts/formula inputs so aggregate scores can be reproduced from JSON.

## Mandatory scientific evidence audit before approval

Before an administrative APPROVED result is possible, Agent 4 must complete and validate each audit item below against the original hypothesis, Agent 2 claim/summary, and the cited original study evidence. The audit is performed even if RS/DS values are high.

1. Compound identity: confirm the tested compound matches the query and the Agent 2 description; flag salts, analogs, metabolites, or another compound as distinct when the source says so.
2. Actual chemical modification or combination: confirm the study actually tested the stated modification or both compounds together. Co-mention, a related analog, or a comparator is not proof of the requested modification/combination.
3. Experimental endpoint: confirm the source measured the requested endpoint rather than a related outcome.
4. Experimental model/species: preserve the model, species, and relevant conditions stated by the original study; unknown details remain unknown.
5. Study type: distinguish experimental, observational/clinical, computational, review, and metadata-only records. Do not present a review or search-result title as an experiment.
6. Measured outcomes: record only outcomes explicitly reported in the cited source, with units/context when available; do not infer missing values.
7. Conclusion scope: compare each Agent 2 conclusion with the source's actual findings, population/model, limitations, and uncertainty. Mark an overstatement when the conclusion extends beyond what the original study establishes.

Every item has source IDs, rationale, and a status. For dimensions outside the hypothesis, use justified NOT_APPLICABLE. Missing or insufficient source material yields PARTIAL or NOT_EVALUABLE, never a silent pass. Any FAIL, incomplete applicable item, invalid source, or overclaim blocks APPROVED and must affect the scientific verdict or administrative decision with a specific explanation. This audit is a deterministic approval gate around evidence-linked model interpretation; the model cannot self-certify a pass without traceable sources.

## Claim validation and deterministic safeguards

- Require exact unique claim-ID set equality for Agent 2 claims and Agent 3 verification outputs. Reject duplicate, missing, unexpected, malformed, and cross-run claim/evidence references with specific audit reasons.
- Validate Agent 3 publication run IDs individually, not only the result wrapper.
- Keep scientific outcome and administrative decision as distinct enums. Remove the fallback that infers contradiction from NEEDS_REVISION.
- Require traceable source references for every factual claim; classify missing attribution separately from invalid IDs, relevant-but-insufficient sources, and unavailable retrieval.
- Enforce deterministic consistency: NOT_EVALUABLE cannot be approved; contradicted cannot be supported; insufficient evidence is not acceptance; retrieval failure is not contradiction; high RS/DS cannot override contradiction or incomplete claim coverage.
- Replace keyword-only AMPA/APABA/NAPQI pathway decisions with evidence-backed, compound-aware, claim-context checks. Retain a rule only when it validates a cited, relevant source relation; otherwise it may raise a review warning but cannot manufacture a scientific verdict.
- Reject invalid JSON, truncated completions, unsupported enums, omitted/duplicate judgments, invented IDs, and context overflow. Preserve the existing one bounded format-repair attempt, then return a transparent abstention/unavailable result.
- Do not substitute numeric defaults when a score is missing. Scores are derived after validation, with status NOT_EVALUABLE when inputs are insufficient.

## Stage 2, network, audit, and frontend behavior

- Preserve current connectors and their explicit unavailable/error states. A single failed external source must not discard evidence from other providers. If all evidence providers fail, retain the current fail-closed abstention and display which providers failed.
- Keep DNS failures distinguishable from a successful search with zero results. Do not turn a DNS failure into an empty scientific conclusion or a fabricated offline source.
- On ChemLLM/Ollama exception, store a safe actionable reason (timeout, service unavailable, or model unavailable when known) and mark Agent 2 failed in both execution_path and stage_errors. Still run Agent 3's original-hypothesis and counter-evidence paths; mark its claim path NOT_RUN_NO_VALID_AGENT2_CLAIMS. Mark Agent 4 skipped because Agent 2 produced no reviewable claims. Do not leave downstream stages waiting.
- Even when Agent 1 yields no current-run records, skip Agent 2 but still attempt Agent 3's independent original-hypothesis and counter-evidence paths. Agent 4 remains skipped without Agent 2 claims and suitable evidence. If Agent 3's providers are also unavailable, record that as retrieval unavailability rather than scientific contradiction.
- Make the stage tracker read the error already passed in callback details. Show failed, skipped, and needs-attention reasons for the same run. Preserve a run correlation ID in events or the callback closure so old messages cannot be displayed as current-run status.
- Keep JSON audit fields additive and preserve current status, evidence, interpretation, verification, judgment, legacy EVS/ARS, RS/DS, and timing keys.
- Update the report's RS/DS descriptions and display score status, component rationale, claim outcomes, source categories, verification coverage, gaps, and limitations. Keep the existing layout and historical audit fallback behavior.
- No dependency installation or change to Ollama model selection is proposed.

## Files changed

### Modify

- agents/judge_agent.py — RS/DS methodology, evidence-aware selection, exact ID validation, source relation and verdict consistency, score derivation, model failure handling.
- agents/contracts.py — add backward-compatible Agent 4 evidence registry/contract fields and exact unique ID/run validation.
- agents/retrieval/source_record.py — canonical evidence reference and serializer helpers; additive metadata fields with defaults if needed.
- agents/literature_verification_agent.py — implement and preserve the three distinct Agent 3 search paths, including hypothesis/counter searches without Agent 2 claims; preserve independent publication identity and retrieval-failure detail; prevent search stance heuristics from being treated as adjudication.
- agents/chemistry_pharmacology_agent.py — consume canonical evidence fields and explicitly treat source text as untrusted data; preserve current model and Agent 2 claim contract.
- agents/orchestrator.py — construct the run-scoped combined evidence registry, run Agent 3 hypothesis/counter paths despite Agent 1/2 gaps, record complete stage failure/skipped states, preserve additive audit fields and legacy keys.
- ui/tracker.py — render callback error/reason details and distinguish failed from skipped.
- ui/report.py — render the new scientific verdict, score contract, claim-level evidence relations, coverage, and limitations while retaining EVS/ARS and old audit fallbacks.
- tests/test_judge_agent.py — update and extend deterministic Judge contract/scoring tests.
- tests/test_scientific_validation_regression.py — add cross-agent regression cases from the acceptance list.
- tests/test_literature_verification_agent.py — test Agent 3 identity, coverage, and failure statuses.
- tests/test_source_record.py — test canonical round-trip and backward-compatible SourceRecord fields.
- tests/test_orchestrator.py — test Agent 2 failure audit and Agent 3/4 skipped states, source outages, and registry handoff.
- tests/test_cosin_frontend.py — test current-run telemetry reasons and historical report compatibility.
- README.md — document the versioned RS/DS methodology and score limitations.

## Implementation report

- COSIN_AGENT4_IMPLEMENTATION_REPORT.md — final status, modified files, exact executed test results, live integration results, and unresolved limits.

No edits to Agent 0 routing, knowledge-graph seed relationships, connector endpoints, requirements, or model names are planned. If source inspection during implementation shows a required compatibility change beyond this list, it will be documented before making that extra change.

## Regression and acceptance test plan

All unit tests will mock external APIs and Ollama. No unit test will rely on live PubChem, DailyMed, PubMed, Europe PMC, or model downloads.

1. Supported assertion with relevant independent records.
2. Partially supported assertion with narrowed scope.
3. Contradicted assertion.
4. Mixed support and contradiction, including the hard approval veto.
5. No relevant Agent 3 records.
6. Irrelevant Agent 3 records.
7. Agent 3 retrieval failure, kept distinct from scientific contradiction.
8. Agent 2 claim without source references.
9. Unknown evidence ID.
10. Valid citation positioned after the first eight Agent 1 records.
11. Agent 3 source absent from Agent 1 but present as a run-scoped, citable independent record.
12. Duplicate Agent 2 claim IDs.
13. Duplicate Agent 3 result IDs.
14. Missing Agent 3 verification result for an expected claim.
15. Cross-run Agent 3 publication/evidence ID.
16. Wrong compound identity.
17. Wrong experimental endpoint.
18. Indirect mechanism mislabeled as direct experimental evidence.
19. High RS with contradictory findings cannot yield approval.
20. High DS with incomplete verification cannot yield approval.
21. Missing scoring inputs return null / NOT_EVALUABLE.
22. Invalid Judge JSON fails closed.
23. Truncated Judge completion fails closed, including done_reason=length.
24. Ollama unavailable/timeout produces a transparent safe result.
25. Multi-compound hypothesis requires every relevant compound to be evaluated.
26. Chemical modification hypothesis requires the stated modification.
27. Combination hypothesis requires a study of the combined use.
28. Toxicity investigation preserves dose/species/endpoint and source limits.
29. Simple factual Workflow A query does not invoke Agent 4.
30. Historical audit JSON remains readable and preserves old EVS/ARS display.
31. One external source DNS/network failure with other providers available still uses current-run records and reports the failed adapter.
32. All evidence providers unavailable leads to a clear abstention with errors, not invented evidence.
33. Agent 2 failure writes a failed execution_path row, still runs Agent 3 hypothesis/counter paths, marks Agent 3 claim search as not run and Agent 4 skipped with reasons, and the UI displays those states.
34. Screenshot mismatch scenario is reproduced or ruled out using one run ID across callback events, audit, and rendered tracker.
35. Canonical evidence serialization preserves ID, provider, original identifiers, title, URL, date, passage, location, retrieval agent, claim association, classification, and run provenance.
36. Agent 3 executes and audits the original-hypothesis search independently of claim results.
37. Agent 3 executes one result path per unique Agent 2 claim and rejects duplicate, missing, or unexpected claim IDs.
38. Counter-evidence search results, provider failures, and query history remain separate from ordinary claim-search results.
39. Agent 3 hypothesis/counter paths still run when Agent 1 has no records or Agent 2 is unavailable; claim path is explicitly NOT_RUN and Agent 4 does not approve.
40. Every numeric RS component has at least one relevant run-scoped evidence ID, a rationale, and an assessed status; zero-without-evidence and invented component scores are rejected.
41. Incomplete RS components produce a PARTIAL aggregate with assessed-weight coverage; no available evidence produces null/NOT_EVALUABLE.
42. Python recomputes RS from the stored versioned weights and component assessments; a model-supplied aggregate cannot override it.
43. PARTIALLY_SUPPORTED contributes 0.5 acceptance while MIXED_EVIDENCE has its own count, is excluded from the DS denominator, and blocks approval.
44. Mandatory scientific audit checks every applicable item: compound identity, real modification/combination, endpoint, model/species, study type, measured outcome, and conclusion scope.
45. A wrong compound, wrong endpoint/model/study type, untested modification/combination, invented outcome, or Agent 2 overclaim fails the mandatory audit and blocks approval.
46. Explicitly NOT_APPLICABLE audit dimensions require rationale and do not fail solely for being outside scope.

Implementation sequence and completion:

1. Added deterministic contracts/tests for the three independent search paths, RS component assessments, scientific audit records, and canonical evidence references.
2. Implemented Agent 3 hypothesis, per-claim, and counter-evidence paths with run-scoped results, query histories, provider failures, and provenance.
3. Kept Agent 3 hypothesis/counter paths running through Agent 1 or Agent 2 gaps; Agent 4 remains fail-closed without reviewable claims.
4. Added the combined run-scoped evidence registry and exact claim/source/run validation.
5. Implemented Agent 4 evidence selection, mandatory scientific evidence audit, component-level RS, distinct DS outcomes, and deterministic aggregation.
6. Updated ResearchOrchestrator stage/audit states and additive contracts while retaining legacy fields.
7. Updated the Streamlit tracker and report without redesign.
8. Ran the focused and complete regression suites; all 84 tests passed.
9. Ran a mocked Workflow B end-to-end audit flow and verified the persisted run record and all three Agent 3 paths.
10. Ran a local Ollama full-flow smoke. Agent 2 produced a claim; Agent 4 rejected malformed model output and abstained. After clarifying required IDs, the Judge-only retry still omitted evidence IDs for `compound_identity`; no score or approval was fabricated.
11. Started the edited Streamlit app on temporary port 8502 and verified the refreshed UI rendered with the revised Stage 4 label. The existing port-8501 server was left untouched. The temporary test server was stopped.
12. Rechecked the pre-existing audit files and removed test-generated run records; historical JSON compatibility is covered by regression tests.
13. Wrote `COSIN_AGENT4_IMPLEMENTATION_REPORT.md` with exact outcomes and remaining operational limits.

Acceptance requires exact claim accounting, valid run-scoped evidence references, transparent source relations and gaps, RS/DS formulas reproducible from stored component judgments, no unsupported approval, clear differentiation of operational failure and scientific contradiction, full audit traceability, and no regressions in Workflow A or historical rendering. Unit tests alone will not be described as scientific validation.
