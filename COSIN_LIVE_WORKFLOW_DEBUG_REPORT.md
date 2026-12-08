# COSIN Live Workflow Debug Report

**Date:** 2026-12-08
**Scope:** Repair the observed Workflow B failures while preserving COSIN's existing agent responsibilities and fail-closed behavior.

## Confirmed Agent 2 failure

The saved run `ddb9d99a9a374147982b769042190d98` records ChemLLM model `hf.co/ceafgnigguh123/ChemLLM-7B-Chat-GGUF:Q4_K_M`, configured generation limit `1800`, `eval_count=1800`, and `done_reason=length`. The prompt used 3,063 tokens; the 2,726-character response ended in an unfinished JSON citation array. The output repeated `E1` instead of finishing the claim object. The configured 4,096-token context also left little headroom for the requested completion.

Agent 2 now uses a scoped 6,144-token context, a 1,400-token initial output limit, and one recovery request capped at 1,800 tokens. The recovery keeps the complete selected evidence context. The model-facing JSON schema uses one `evidence_ref` string per claim, with at most five claims; COSIN converts that citation to its existing internal `evidence_ids` list. Parseable JSON is also checked against claim, reference, and size constraints. A truncated or invalid response gets one recovery attempt; a second failure preserves diagnostics and is rejected without claims.

This schema change was based on a live observation: ChemLLM returned valid JSON with `done_reason=stop` and 854 generated tokens, but repeated `E1` five times in each of four looping claims. The response was rejected. The local model did not honor JSON Schema `uniqueItems`, so the revised output contract avoids generating reference arrays.

## Agent 3 partial execution

Agent 3 receives Agent 2's failure code explicitly. When Agent 2 fails, Agent 3 continues the original-hypothesis and counter-evidence searches, records the claim path as `SKIPPED_AGENT2_FAILURE`, and reports an overall partial status when those independent searches are available. The report and progress tracker show the requested explanation when both independent paths completed; they describe unavailable paths as partial instead of claiming completion. If Agent 2 returns a valid evidence-gap result with no claims, the claim path remains `NOT_RUN_NO_AGENT2_CLAIMS`.

The regression test confirms that original and counter-evidence searches remain separate and retain their records after Agent 2 failure. Claim searches are not fabricated or attempted without valid claims.

## Paper classification

The cited paper is Beara et al., *Medicinal Chemistry* (2020), 16(1), 63–68, DOI `10.2174/1573406415666190208150253` ([full paper](https://iris.uniroma1.it/retrieve/e3835326-d22b-15e8-e053-a505fe0a3de9/Beara_The%20effects_2020revised.pdf)). It studies trifluoromethylated compounds, including beta-lactams, a beta-amino ester, and an imidazoline, in human leukemic U937 macrophages, measuring PGE2/TXA2 production and related expression. It does not test fluorinated aspirin. Aspirin is mentioned as a comparator/background drug.

The Agent 1 classifier now requires explicit text evidence linking the requested modification to the named compound before assigning exact direct evidence. The paper is classified as closely related experimental evidence for the broader inflammatory endpoint, not direct support for fluorinated aspirin. Model/species parsing uses word boundaries, preventing `rat` from matching inside words such as “substrates”; U937 is identified as a human cell line.

## Experimental comparison and hazard display

The four PubChem rows in the screenshot are distinct safety/hazard notes for CID 2244, not four experimental comparisons. COSIN now deduplicates exact repeated findings using source identity and normalized finding text, preserves distinct hazard findings, and leaves unsupported dose, species, route, duration, and endpoint fields unspecified. PubChem hazard notes and DailyMed label warnings are labeled and displayed separately from experimental comparisons.

When the run has no validated study-specific comparison data, the report displays: **“No validated study-specific experimental comparison available.”**

## Agent 4 and error reporting

Agent 4 remains skipped when Agent 2 provides no valid non-empty claim set. RS and DS remain `NOT_EVALUABLE`; the mandatory audit is incomplete and approval remains blocked. The skipped-stage result carries the loaded score method version (`agent4_alignment_v1`) without inventing scores. Stage exception details are now preserved in the audit and shown in the granular diagnostics and console output.

## Retrieval timing findings

The new live retrieval run recorded 18 sequential adapter calls over 36.929 seconds. Eight PubMed calls totaled 16.417 seconds (2.052 seconds average); eight Europe PMC calls totaled 16.415 seconds (2.052 seconds average). The PubChem and DailyMed lookups each took 2.047 seconds. Each provider call failed while trying to connect to the configured proxy at `127.0.0.1:9`; the error occurred before response parsing. The measured calls reported zero COSIN-level retries. Retrieval remains sequential and its priorities are unchanged.

The screenshot's earlier 110.373-second Stage 1 run had no per-provider timing records, so its exact provider split cannot be reconstructed. The current environment's refused proxy also prevented a live comparison against available external APIs. The new run telemetry records provider, operation/query, elapsed time, outcome, record count, adapter-call count, and retry count for subsequent runs.

## Verification results

### Mocked regression suite

`python -m unittest discover -s tests` — **94 tests passed**. Coverage includes complete structured Agent 2 output, truncation, `done_reason=length`, bounded recovery success/failure, safe abstention, no claims after failure, all three Agent 3 paths and partial status, the trifluoromethylated-paper classification, hazard deduplication and unspecified conditions, method-version reporting, and UI consistency.

`git diff --check` completed without whitespace errors. Python compilation of `agents` and `ui` completed successfully.

### Live local-model and external-provider runs

| Run | Retrieval/model mode | Result |
|---|---|---|
| `6107e7364af14675acfa07507ada91f1` | Live Workflow B retrieval and Agent 3; no evidence could be retrieved | Stage 1 took 36.929 s; external calls failed at the configured proxy. Agent 2 correctly skipped for lack of current-run evidence; Agent 3 was unavailable; Agent 4 remained skipped. |
| `eb172b5d3bf9423e8d4a2853c4a415bb` | Live local ChemLLM and live Agent 3 using the five saved Agent 1 records | ChemLLM completed normally (`done_reason=stop`, `eval_count=132`, `total_duration≈15.18 s`). Its generated claim did not align with the question and cited text, so COSIN returned `INSUFFICIENT_EVIDENCE` with zero accepted claims. Agent 3's external providers were unavailable; Agent 4 correctly remained skipped. The result carried `agent4_alignment_v1`. |

The live local-model run confirms that the new bounded request no longer truncates on the observed input and that an unsupported model statement does not become an accepted claim. A live bounded-recovery retry was not needed in that final run; recovery success and failure are covered by mocked regressions. Agent 4 was not invoked in the live replay because no valid Agent 2 claims existed, which preserves the approval gate.

## Files changed for this repair

- Agent 2 structured generation and Ollama request context: `agents/chemistry_pharmacology_agent.py`, `agents/ollama_client.py`
- Agent 4 score-method version on skipped runs: `agents/judge_agent.py`
- Agent 3 failure handoff/status and orchestration diagnostics: `agents/contracts.py`, `agents/literature_verification_agent.py`, `agents/orchestrator.py`
- Evidence classification, retrieval timing, and hazard contexts: `agents/knowledge_agent.py`, `agents/retrieval/pubchem_connector.py`, `agents/retrieval/source_record.py`
- Reporting and diagnostics: `app.py`, `ui/evidence.py`, `ui/report.py`, `ui/tracker.py`
- Regression tests: `tests/test_app_output.py`, `tests/test_chemistry_pharmacology_agent.py`, `tests/test_cosin_frontend.py`, `tests/test_knowledge_agent_v2.py`, `tests/test_literature_verification_agent.py`, `tests/test_ollama_client.py`, `tests/test_orchestrator.py`, `tests/test_pubchem_connector.py`

## Remaining limitation

The external retrieval providers could not be validated live from this environment because outbound requests were blocked by the configured proxy. Run COSIN from a network environment where PubChem, DailyMed, PubMed, and Europe PMC resolve and are reachable to confirm live retrieval. No evidence was fabricated, and the failed live run remained abstained/partial rather than approved.
