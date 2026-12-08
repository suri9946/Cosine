# COSIN Agent 4 Scientific Validation Diagnostic Report

**Status:** Diagnostic baseline completed; implementation proceeded after the researcher's explicit PROCEED approval
**Date:** 2026-12-07
**Scope:** Agent 4 data flow and the reported Stage 2 / external retrieval failures

## Executive summary

The Stage 2 failure in the audit matching the screenshot is an Ollama failure, not a consequence of PubChem or DailyMed DNS errors. That run retrieved five current-run literature records from PubMed and Europe PMC, then Agent 2 failed with OllamaUnavailable after 182,375 ms. The saved audit contains only the exception class, so it cannot distinguish a connection failure from an inference timeout.

A separate saved run for the same ibuprofen question had zero current-run evidence because DailyMed, PubMed, and Europe PMC returned connection errors and PubChem was unavailable. In that run the orchestrator correctly abstained before Agents 2–4. Thus external DNS failure is a separate retrieval availability problem; it does not explain the five-record run's ChemLLM failure.

The screenshot's no-current-run-evidence caption conflicts with its displayed five records and with the corresponding saved run. The screenshot's saved report remained visible in Edge during post-implementation inspection, including the old EVS/ARS wording and the same contradictory caption. The revised app was then started on a separate temporary port and rendered the updated Stage 4 description and initial workflow successfully. The existing port-8501 process was not interrupted. Mocked regression coverage confirms that callback error details now render and that Agent 2 failure produces a failed execution-path row while downstream stages receive explicit states.

Agent 4 has confirmed scientific-validation defects in RS/DS scoring, citation selection, evidence identity, claim-set validation, verdict separation, and output contracts. This report records them without changing application code.

## Inspection boundary at diagnostic time

Inspected the actual implementations of:

- Agent 0 routing, Agent 1 retrieval and EvidencePackage assembly, Agents 2–4, and ResearchOrchestrator.
- SourceRecord, EvidencePackage, Agent3Input, Agent4Input, ClaimVerification, LiteratureVerificationResult, ClaimJudgment, JudgeResult, and ResearchRun.
- Streamlit run submission, telemetry tracker, report, evidence display, and audit serialization.
- Existing Judge, scientific regression, Agent 3, SourceRecord, orchestration, and frontend tests.

No AGENTS.md instructions were found in the workspace. At diagnostic time, the worktree had two pre-existing untracked run audit files, which were not edited or removed. No source code, dependencies, configuration, or tests were changed or run during that initial diagnostic phase.

## Actual production data flow

1. cosin_app.py creates a cached ResearchOrchestrator, loads the local knowledge index, and calls run(question, on_progress=...).
2. Agent 0 calls route_query on the exact question. The returned workflow selects the factual Workflow A or hypothesis-investigation Workflow B path.
3. Workflow B calls KnowledgeAgent.retrieve_hypothesis. Agent 1 invokes PubChem, DailyMed, PubMed, and Europe PMC adapters, normalizes and ranks SourceRecord objects, evaluates evidence coverage, and may use the knowledge graph to generate follow-up literature searches. The graph seeds are for discovery; the no-evidence gate counts retrieved SourceRecords, not seed edges as scientific source documents.
4. ResearchOrchestrator converts Agent 1 SourceRecords into a separate evidence dictionary for Agent 2. Agent 2 selects a limited prompt context, asks ChemLLM through Ollama, validates its claim references against that prompt context, and returns claims plus a structured summary.
5. Agent3Input carries the run ID, verbatim original hypothesis, EvidencePackage, Agent 2 summary, and Agent 2 claims. Agent 3 searches PubMed and Europe PMC per claim and returns LiteratureVerificationResult with candidate LiteratureRecord dictionaries, stance buckets, query history, provider errors, and run IDs. It also performs a separate original-hypothesis query after claim processing. However, that hypothesis result is not consumed by Agent 4. The attempt-3 counter-evidence query is folded into the same per-claim record collection and stance buckets rather than preserved as its own path.
6. Agent4Input carries the same run-scoped EvidencePackage, original hypothesis, Agent 2 summary and claims, and Agent 3 findings. JudgeAgent builds its own Agent 1 evidence dictionaries, calls the Llama/Ollama model, applies deterministic checks, and returns JudgeResult.
7. ResearchOrchestrator stores the final ResearchRun as JSON using a temporary file and replace. The Streamlit report reads both run objects and historical dictionaries.

Workflow A deliberately skips Agents 2–4. The failing ibuprofen mechanism question routes to Workflow B, as expected.

## Actual Agent 4 contracts

Agent4Input requires run_id, original_hypothesis, evidence_package, agent2_summary, agent2_claims, and agent3_findings. It checks the EvidencePackage run ID and Agent 1 provenance, checks that Agent 2 evidence references exist in the package, and checks the top-level Agent 3 run ID when present. It does not require unique Agent 2 IDs at this boundary and does not validate every Agent 3 claim ID or every Agent 3 publication run ID. It has no typed contract for separate original-hypothesis, per-claim, and counter-evidence search paths, nor for component-level RS assessments or a mandatory scientific evidence audit.

ClaimJudgment has claim_id, administrative decision, rationale, evidence_ids, warnings, claim_verdict, EVS, ARS, and ARS status. JudgeResult has status, claims, answer, reasons, model/raw output, EVS/ARS, relevance_score, decision_score, and score_breakdown. It does not provide a separate overall scientific verdict, explicit score-calculation status, verification coverage, or typed evidence-gap and source-stance collections.

ResearchRun is the persisted product contract. It preserves legacy EVS/ARS and has optional RS/DS/score_breakdown fields. The frontend already displays EVS/ARS and RS/DS, but its RS/DS explanation describes the old retrieval-coverage interpretation.

## Reported run evidence and Stage 2 diagnosis

Two saved records match the same question:

| Run evidence | Retrieved current-run records | Retrieval state | Agent 2 / downstream state |
| --- | ---: | --- | --- |
| Audit with five ranked records; adapter state matches screenshot | 5 | PubChem unavailable; DailyMed, PubMed, and Europe PMC available | Agent 2 error is OllamaUnavailable after 182,375 ms; Agents 3–4 were not invoked |
| Later zero-record audit | 0 | PubChem unavailable; DailyMed, PubMed, and Europe PMC errored with connection failures | Agents 2–4 were skipped and the run abstained |

The first audit's retrieval assessment says five records came from Europe PMC and PubMed. Its stage_errors identifies Agent 2 as OllamaUnavailable. Its execution_path stops after Agent 1, despite the Agent 2 error and timing being recorded elsewhere in the audit. This confirms incomplete stage audit data. The long duration is consistent with a local model request waiting near the configured Ollama chat read timeout, but the audit stores only the exception class; the exact timeout-versus-connection cause is unconfirmed.

The later zero-record audit correctly does not invoke Agent 2. Its errors are the expected result of upstream DNS/network failures. When one provider is available, Agent 1 can continue with other providers; when all evidence providers fail, the current behavior abstains rather than generating unsupported science. Under the requested amendment, Workflow B must still let Agent 3 attempt its independent original-hypothesis and counter-evidence paths when Agent 1 has no records; the Agent 2 claim path and Agent 4 remain unavailable in that case.

The two audit records explain the conflicting display. The no-current-run-evidence message is emitted only when the evidence list is empty. It cannot describe the five-record run that failed in Agent 2. A controlled run is required to determine whether the screenshot joined stale or mixed telemetry or came from another submission.

## Confirmed Agent 4 defects

### 1. Relevance Score measures keyword coverage, not the specified construct

JudgeAgent._calculate_rs_ds tokenizes the original hypothesis and Agent 1 record title/content, then computes average token overlap. It does not compare Agent 2's summary or assertions with Agent 3's independent findings. It can reward co-occurring terms without the same modification, endpoint, model, or outcome, and its reported meaning is not the required RS.

### 2. Decision Score can award acceptance without classified support

The current DS uses Agent 3 supporting/contradicting record lists. For a record-bearing claim with neither list populated, it assigns 0.5. That treats unclassified or neutral evidence as partial acceptance. It does not derive the score from validated assertion outcomes or adequately expose verification coverage.

### 3. Citation validation occurs after arbitrary evidence truncation

Agent 4 converts the package to an ordered dictionary, takes only the first max_evidence records, then validates Agent 2 references against those selected IDs. A valid citation outside the first eight can therefore be rejected solely because of its position. The maximum is applied to context instead of evidence-aware selection.

### 4. Agent 3 publications are not Agent 4 citation references

Agent 3 returns independent literature records, but Agent 4 only allows citations from the selected Agent 1 evidence dictionary. Agent 3 record IDs are therefore not independently citable in Agent 4 judgments. The top-level verification run ID is checked, but run IDs on returned publication records are not validated by Agent4Input.

### 5. There is no canonical evidence serialization

SourceRecord uses title and content. The orchestrator creates a separate mapping using source_title and text, while Agent 2 and Agent 4 each construct their own context shapes. Agent 3 uses LiteratureRecord with abstract and provider identifiers. Publication date is stored inconsistently in metadata; SourceRecord has no explicit retrieval-agent, original source-identifier, document-location, or claim-association fields. This makes prompts, validation, audit, and frontend references drift-prone.

### 6. Claim identity validation is not exact at the Judge boundary

Agent3Input enforces unique IDs for the Agent 2 claims it receives. Agent4Input does not. JudgeAgent compares claim-ID sets for Agent 3 coverage and also checks only the number of returned judgments. Duplicate result IDs can preserve the same count while a different expected ID is missing. The same issue applies to duplicate Agent 3 verification rows. Unknown evidence and cross-run Agent 3 record references are not fully checked.

### 7. Scientific verdict and administrative decision are conflated

When the model omits a verdict, JudgeAgent derives it from the administrative decision: NEEDS_REVISION becomes CONTRADICTED, and APPROVED_WITH_LIMITATIONS becomes MIXED. The available scientific taxonomy omits PARTIALLY_SUPPORTED, MIXED_EVIDENCE, NEUTRAL, and VERIFICATION_UNAVAILABLE. An administrative revision request is not proof of scientific contradiction.

### 8. The model controls numeric EVS/ARS and receives fallback scores

The Judge prompt asks the LLM to assign EVS and ARS. If values are absent, deterministic-looking defaults are substituted from the administrative decision. These are not reproducible evidence-derived values. RS and DS are calculated separately but the DS inputs are unvalidated Agent 3 stance buckets.

### 9. Verdict consistency has gaps

There are useful fail-closed rules for missing citations, NOT_EVALUABLE, and insufficient evidence. However, the deterministic contradiction rule only forces NEEDS_REVISION when a contradicted verdict has EVS above 40. A contradicted verdict with a low model score can retain an approval decision. Overall decisions also lack the requested hard guard against incomplete verification and unresolved contradictory findings overriding high scores.

### 10. Pathway safeguards are not evidence-backed

AMPA/APABA and NAPQI regular-expression checks can force a contradiction based on terms appearing in claim text and a broad paracetamol-scope check. They do not validate the cited source or directly establish the biological relation. A keyword guard cannot serve as compound-aware scientific proof.

### 11. Agent 3 search paths are incomplete and its search stance/relevance are heuristic

Agent 3 currently searches individual Agent 2 claims and runs an original-hypothesis query, but its hypothesis results are not consumed by Agent 4. Its attempt-3 counter query is merged into ordinary claim results. The three search paths therefore are not independently traceable in the audit. Agent 3 also cannot run its hypothesis/counter paths when Agent 1 evidence is empty or Agent 2 fails because the orchestrator returns early. Agent 3 classifies stance using generic positive/negative words and relevance using term overlap plus a triflusal special case. This helps discovery triage but is not assertion-level scientific adjudication. Agent 4 must not treat these buckets as validated support. Broad exception swallowing on counter-evidence and hypothesis searches can hide retrieval failures from the result contract.

### 12. Judge model output validation is incomplete for the requested failure modes

The Judge retries invalid JSON once and fails closed if Ollama errors. It checks done=false but does not explicitly reject done_reason=length/max_tokens as Agent 2 does. The schema requires numeric EVS/ARS and the implementation fabricates fallback values if they are absent. Exact unique-ID-set equality and a complete missing/duplicate/unexpected result report are absent.

### 13. Output and frontend do not expose the full requested adjudication

The current output lacks typed overall scientific verdict, decision/administrative distinction, score status/rationale, per-claim RS, independent evidence references and stance, assertion coverage counts, and audit-completion status. The report caption currently states that RS summarizes the retrieved-record hypothesis coverage and DS summarizes Agent 3 verification, reflecting the flawed methodology.

## Confirmed telemetry defects and operational boundary

- On an Agent 2 exception, ResearchOrchestrator notifies Agent 2 as failed and writes stage_errors, but returns before appending an Agent 2 failure row to execution_path and without marking Agents 3–4 skipped. Their UI states can remain waiting.
- cosin_app.py stores exception text in callback details. ui/tracker.py looks for a separate state.error field, so it does not display the error detail currently sent by the orchestrator.
- The empty-evidence branch marks Agents 2–4 skipped with a clear reason. It is different from the Agent 2 Ollama exception branch.
- PubChem and DailyMed DNS errors are external connectivity failures. Existing connectors normalize these into unavailable/error states, and Agent 1 continues when other sources respond. Code can make that condition clearer and keep the partial-evidence behavior; it cannot restore machine DNS or guarantee remote service availability.
- A local Ollama installation/model that cannot complete a request cannot be made available by the scientific scoring changes. The implementation can surface a safe, precise operational reason and abstain without fabricating an answer.

## Amendments requested before implementation approval (now implemented)

The researcher requested four plan amendments and approved implementation with `PROCEED`. The revised scoring and evidence contracts are now in the application and regression tests:

1. Agent 3 must independently search the exact original hypothesis, every material Agent 2 claim, and counter-evidence. Store these as three distinct search-path results in the audit. A hypothesis and counter-evidence search must still be attempted when Agent 1 has no records or Agent 2 fails; claim-level search is marked not run when no valid claims exist.
2. Decision Score must distinguish PARTIALLY_SUPPORTED from MIXED_EVIDENCE. Partial support is scored as partial acceptance; unresolved mixed evidence is counted and reported separately, excluded from the numerical DS denominator, and blocks approval.
3. Each RS component assessment must include relevant run-scoped evidence IDs, rationale, and assessment status. Python code validates and calculates the aggregate RS. Any incomplete component set or partial evidence coverage makes aggregate RS status PARTIAL; missing dimensions are not treated as zero or irrelevance.
4. Before any approval, a mandatory scientific evidence audit must check compound identity, the actual chemical modification or combination, experimental endpoint, model/species, study type, measured outcomes, and whether Agent 2's conclusion exceeds the original study findings. Missing or failed applicable checks block approval.

The revised upgrade plan below specifies the data contracts, stage behavior, deterministic formulas, implementation order, and regression coverage needed for these requirements.

## Integration verification results

- The screenshot matched the old saved ibuprofen run in the Edge tab: Stage 1 showed five records while Stage 2 failed and its caption incorrectly said no current-run evidence; Stages 3–4 remained waiting. The same page showed the old EVS/ARS report copy. This is stale prior-run UI state, not a fresh render of the edited code. The port-8501 server was already occupied, so it was left untouched; the revised Streamlit app was instead started on port 8502, where its updated workflow form, waiting stages, navigation, and Stage 4 label rendered. The temporary browser tab and server were closed afterward.
- A mocked Workflow B end-to-end run verified one run ID across execution-path/audit data, all three separate Agent 3 paths, and serialized additive score/audit fields. Frontend regression tests verify error details and historical audit fallbacks.
- A local Ollama smoke confirmed the configured Agent 2 model could produce a claim. The first live Judge response had duplicate/unknown RS component IDs; after the prompt explicitly listed IDs and generation tokens were increased, a Judge-only retry still omitted evidence IDs for the required `compound_identity` audit item. Agent 4 returned `NEEDS_MORE_EVIDENCE` / `INSUFFICIENT_EVIDENCE` without a score or approval. This is a fail-closed model-contract result, not scientific validation.
- The original 182-second Stage 2 exception is saved only as `OllamaUnavailable`; its precise timeout-versus-connection cause cannot be recovered from that historical audit. The updated tracker displays callback error detail when a current failure event supplies it.
- Historical audit dictionaries remain readable in the regression tests. The two pre-existing ibuprofen run JSON files were preserved; only test-generated run files were removed.

## Backward-compatibility constraints

Preserve Workflow A routing and its no-LLM behavior; preserve Workflow B's existing agents and connectors; retain SourceRecord and EvidencePackage identity; retain existing ResearchRun JSON keys and legacy EVS/ARS; keep historical audit JSON readable; keep the current Streamlit layout and Ollama models unless a concrete compatibility defect is demonstrated. New fields should have defaults and serialization should remain additive where possible.

## Validation performed during the diagnostic phase

The initial approval-gated phase used read-only source inspection and saved-audit inspection. No unit, integration, browser, or live Ollama tests were executed then. The post-approval implementation and verification results are recorded below.

## Implementation and verification after PROCEED

- Agent 3 now preserves original-hypothesis, per-claim, and counter-evidence search paths separately with run-scoped evidence IDs, query histories, provider errors, and publication/provider provenance. Hypothesis and counter searches run even if Agent 1 has no records or Agent 2 fails.
- Workflow B records Agent 2 failure details in `stage_errors` and `execution_path`, continues independent Agent 3 searches, and marks Agent 4 skipped when Agent 2 has no reviewable claims. The tracker now renders callback error details.
- Agent 4 now validates exact claim IDs and cited evidence before bounded context selection, returns separate scientific outcomes and administrative decisions, calculates versioned RS and DS in Python, and requires evidence-backed component and seven-item scientific-audit records before approval.
- The report and audit JSON preserve the three search paths, RS component rationale/status, DS outcome counts and exclusions, scientific audit checks, verdict, administrative decision, coverage, and gaps. Legacy score fields remain serializable.
- Regression verification: `84 passed` under the project `.venv312` Python interpreter. A mocked full Workflow B test verified the persisted audit JSON and all three Agent 3 paths. `git diff --check` passed.
- PubChem/DailyMed DNS recovery was not verified because it depends on the host's DNS/network. The reported provider errors remain availability failures; the implementation keeps them separate from scientific contradiction and proceeds with other available evidence. Local Ollama inference was exercised as described above. The app code cannot restore machine DNS or guarantee that the external providers remain reachable.
- Test-generated run JSON files were removed after verification. The two pre-existing saved run audit files remain untouched.

No scientific-accuracy or clinical-safety claim is made from automated tests or retrieved evidence.
