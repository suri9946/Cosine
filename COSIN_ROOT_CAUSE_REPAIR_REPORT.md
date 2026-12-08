# COSIN Root-Cause Repair Report

**Date:** 2026-12-09
**Scope:** The screenshots of run `43da6ebe94724996ad4b895a6436c342` and the attached repair specification.
**Outcome:** The demonstrated false-entity and evidence-grounding paths are repaired. The external literature/chemistry providers could not be validated live on this machine because its configured proxy rejects outbound connections. The full live Judge path therefore remains unverified against retrieved scientific evidence.

## What failed in the screenshot run

The saved run and screenshots show one failure chain, not independent UI defects:

1. Agent 0's `extract_all_compounds` used an arbitrary first-token fallback when no known drug matched. The query word `introducing` became the primary compound, so PubChem and DailyMed received an English verb as an identity query and the report had no valid structure.
2. The modification parser only recognized a narrow “adding … to” form. It did not represent the screenshot's “introducing fluorine into a molecule” as a parentless chemical modification with three requested endpoints.
3. Agent 1's relevance classifier treated broad keyword overlap as direct evidence. “Career stability,” ankle stability, causal stability, fluorescent proteins, and silylboranes were returned as direct evidence even though they did not document the requested fluorination hypothesis. A successful PubMed response was mistaken for relevant evidence.
4. Because those records passed the relevance gate, Agent 2 received them and produced four near-identical claims repeating the silylborane abstract. Duplicate source IDs did not prevent duplicate claim text.
5. Agent 3 generated broad queries from lexical tokens and could return candidate records without retaining evidence IDs on every displayed claim result. Candidate retrieval was treated too much like verification.
6. Agent 4 was asked to assess all four claims and the full audit in one structured generation. The saved run records `prompt_eval_count=2050`, `eval_count=2400`, `done_reason=length`, and a response of about 5,600 characters. The first response was truncated; retrying the same oversized payload failed too. The existing fail-closed fallback left assessments null and correctly blocked approval, but the call shape made truncation likely.
7. Provider reporting blurred no-match results with provider failures. The screenshot's PubChem query was not found, DailyMed search completed without a matching label, PubMed returned records, and Europe PMC timed out. The report displayed `UNAVAILABLE`/`ERROR` without enough distinction between those conditions.

The screenshot run took 484.78 seconds: Agent 1 102,740 ms; Agent 2 66,227 ms; Agent 3 200,016 ms; Agent 4 105,579 ms. Repeated retrieval and an overly broad Judge request added work after the initial relevance failure.

## Repairs made

### Agent 0 and routing

In `agents/agent0_router.py`, removed the arbitrary first-token compound fallback, expanded generic scientific-term exclusions, and generalized modification detection to introducing, incorporating, substituting, and replacing. A generic molecule is no longer promoted to a parent compound. A no-parent modification is routed to Workflow B with explicit ambiguity and unresolved structure status. Named compounds remain extractable, but an unspecified substitution position stays unresolved. The three screenshot endpoints are captured without reporting nested duplicate endpoint strings.

### Agent 1 and provider handling

In `agents/knowledge_agent.py`, direct evidence for a proposed modification now requires a named parent, explicit modified-target identity, a requested endpoint, literature source, and an experimental model. Related experimental evidence requires the modification and endpoint to appear with an experimental model. Irrelevant records are filtered out before Agent 2. The fluorination query is generated from modification and endpoint terms when the parent is absent. Similar-work search still runs after direct coverage and KG fallback decisions and cannot upgrade the direct-evidence gate. Identical Agent 1 queries are deduplicated, and failed study-identity lookups are cached for the run.

In `agents/retrieval/pubchem_connector.py`, network and malformed-response failures are no longer collapsed into not-found results. Identity, property, timeout, and optional enrichment paths are distinguished. In `agents/retrieval/dailymed_connector.py`, successful empty searches now return `EMPTY_RESULTS`; timeout, malformed payload, provider error, and empty-name skip are separately represented. In `agents/literature_verification_agent.py`, PubMed and Europe PMC response shapes are checked; a provider failure does not discard records from the other provider.

No provider endpoint was changed because source inspection did not establish an invalid endpoint or HTTP method. Live external access is blocked as described below, so the service URLs and current availability cannot be certified from this run.

### Agent 2 and Agent 3

In `agents/chemistry_pharmacology_agent.py`, Agent 2 rejects irrelevant, compound-mention-only, and unclassified records. A fluorination claim and its cited source must both document fluorinated chemistry and a requested endpoint; named compounds must appear in both. Duplicate normalized claim text merges all evidence attribution, supporting/contradicting IDs, directness, and experimental context. Empty or unusable evidence returns a structured evidence-gap summary; malformed or truncated output still fails closed.

In `agents/literature_verification_agent.py`, Agent 3 builds a focused fluorination query with the endpoints from the researcher's text, removes generic filler, rejects irrelevant candidate records, preserves evidence IDs on claim results, and marks a claim `IRRELEVANT` without spending more provider calls when its text is off-topic. A search hit remains a candidate, not a scientific verdict.

### Agent 4, orchestration, and report

In `agents/judge_agent.py`, multi-claim assessments are performed one claim at a time with that claim's Agent 3 paths and bounded evidence context. Python still calculates RS and DS using the existing scoring method. Missing values remain partial, incomplete mandatory audit items block approval, mixed evidence remains separate from partial support, and invalid/truncated model output safely abstains. The context size is set to 6,144 for the Judge request because the saved run's 2,050 prompt tokens plus a 2,400 token output cap exceeded the default 4,096 context.

In `agents/orchestrator.py`, Workflow A still skips Agents 2–4. Workflow B still runs Agent 3's independent hypothesis and counter-evidence searches when Agent 2 has no claims. Agent 2 now returns an explicit local evidence gap on insufficient retrieval, and the orchestrator suppresses any claims returned when Agent 1's result is insufficient. Agent 4 is skipped when no valid claims exist. Legacy retrievers without relevance labels are marked `UNCLASSIFIED` so Agent 2 cannot treat them as evidence by default.

In `ui/report.py` and `ui/sources.py`, provider errors/timeouts are shown separately from empty/not-found results; the source view shows relevance classification; the Agent 3 section shows evidence IDs.

## Validation

### Automated tests

Command run:

```powershell
.\.venv312\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

Result: **108 tests passed.** New and updated coverage includes:

- Generic fluorination without a named parent, and named parent with no invented position.
- Agent 1 and Agent 3 endpoint-focused fluorination searches.
- Rejection of screenshot-like silylborane evidence.
- Empty, malformed, timeout, and not-found provider responses.
- Preservation of Europe PMC records when PubMed times out.
- One study-identity lookup per failed name across multiple records.
- Agent 2 duplicate claims with merged attribution and unclassified-source rejection.
- Agent 3 irrelevant-claim classification and traceable evidence IDs.
- Bounded claim-level Judge calls, deterministic scores, contradiction handling, and audit blockers.
- Workflow A isolation, Agent 2 evidence-gap handling, and cross-run isolation.

The test suite now writes orchestrator audit output under dedicated test directories and cleans those outputs, leaving the saved user runs untouched.

### Live provider probes

Live probes were run for PubChem, DailyMed, PubMed, and Europe PMC. Each failed with `ProxyError`; the machine's configured proxy endpoint is `127.0.0.1:9`. The connector status remains `ERROR` for these requests, rather than being reported as no matching study. These results establish the current environment boundary, not an API outage or endpoint defect.

### Live model probes

Ollama responded to `/api/tags` and listed both configured models:

- `hf.co/ceafgnigguh123/ChemLLM-7B-Chat-GGUF:Q4_K_M`
- `llama3.2:3b`

Each model executed a small structured-JSON request successfully (`done_reason=stop`; 7 and 6 generated tokens respectively). The exact screenshot pipeline run did not invoke either model because provider failure left it with no evidence to summarize or adjudicate.

### Exact-hypothesis end-to-end run

The exact screenshot hypothesis was submitted to the live orchestrator with audit output isolated in a temporary workspace directory, which was removed after the run.

- Workflow B; compound `none`.
- Agent 1: zero source records; PubMed and Europe PMC status `ERROR` due the proxy.
- Agent 2: `INSUFFICIENT_EVIDENCE`, zero claims.
- Agent 3: `UNAVAILABLE` because both search providers were unreachable.
- Agent 4: skipped; there were no claims to assess.
- Final status: `ABSTAIN`; scientific verdict `NOT_EVALUABLE`.
- Timing: Agent 1 12,243 ms; Agent 2 0 ms; Agent 3 8,181 ms; total 20,435 ms.

This is the expected safe outcome when evidence providers cannot be reached. Its timings are not comparable with the screenshot run because the screenshot had provider results, model calls, four claims, and a full Judge review.

## Remaining limitations

- Live provider validation and a full live claim-level Agent 4 assessment remain unverified until the configured proxy permits access to the four external providers.
- The local models are reachable and their JSON-format calls succeed, but this run did not feed them live scientific evidence. Unit tests cover the full structured Agent 2 and Agent 4 contracts.
- The saved screenshot audit is historical and was not rewritten. A fresh run is needed after provider network access is restored to replace the screenshot's old output with a new scientific result.

Task-by-task implementation and test status is maintained in [COSIN_IMPLEMENTATION_CHECKLIST.md](COSIN_IMPLEMENTATION_CHECKLIST.md).
