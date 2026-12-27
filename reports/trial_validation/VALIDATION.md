# ASPREE question review

27 December 2026 · Engineering diagnostic · One authorized live rerun

**The live rerun recovered the cited outcome and reached Agent 4. COSIN withheld approval.** Agent 3 retrieved the same publication again during claim verification. The Judge model omitted a required source relation. COSIN rejected the response and used its deterministic fallback. The recorded scientific verdict was `NEUTRAL` and the administrative and execution statuses were `NEEDS_MORE_EVIDENCE`. The run recorded a technical failure. A neutral fallback verdict cannot establish that a trial found no difference.

## What went wrong

| Saved execution | Observation |
|---|---|
| [Latest ASPREE submission](../../data/processed/runs/d3b2840c65b84969bd38c2d37c418e50.json) | Workflow B was appropriate for the explicit verification request. Agent 0 missed the endpoint and control. Agent 1 searched general trial terms and treated a hearing substudy and reviews as direct evidence. Four of five retained texts were truncated. Agent 2 cited an unrelated record, Agent 3 found the original paper later and Agent 4 was skipped. Final status was `ABSTAIN` after 173.420 seconds. |
| [Earlier ASPREE wording](../../data/processed/runs/32820d8ab2a14b7d87b8d43fd3c77652.json) | The router classified the question as ambiguous. PubChem and PubMed timed out. The extractive draft quoted a dementia outcome even though the question concerned major bleeding. No answer was approved. |
| [Caffeine lookup](../../data/processed/runs/6375c53aeba44276a66a9bcc9d375421.json) | Workflow A retained the named receptor. PubMed timed out. Europe PMC returned records but no qualifying answer survived selection. The saved audit lacks the discarded abstracts, so their scientific relevance cannot be determined retrospectively. |

## Authorized live execution

[Open the isolated audit](live_f52e59154e27/dc98affc5d82439e8eba0ee504ba1081.json). COSIN ran the exact latest question through the Python 3.12 interactive worker with the configured models. The original historical JSON files were left in place.

| Stage | Elapsed | Observed outcome |
|---|---:|---|
| Agent 0 | 0.049 s | Workflow B retained ASPREE, aspirin, older adults, major hemorrhage and placebo. |
| Agent 1 | 50.250 s | The model generated an inadequate plan and an acronym-only query. The controller rejected it and used the scoped fallback. PubChem, PubMed and Europe PMC responded. Two trial reports were retained alongside identity records. |
| Agent 2 | 24.670 s | One model claim passed citation screening. Its full text occurred verbatim in the cited abstract. |
| Agent 3 | 15.020 s | Original, claim and counter-evidence paths ran. The claim search rediscovered PMID 30221597. It provided zero independent confirmations. |
| Agent 4 | 66.913 s | The model omitted the Agent 1 citation from its relation list despite a retry. The fallback audit also missed the study design. Approval remained blocked. |
| Total including overhead | 156.921 s | `NEEDS_MORE_EVIDENCE` with `actual_answer_approved = false`. |

Agent 2's evidence ID `73159c67-d5f9-461f-9ab6-0cabd46bf946` maps to [PubMed 30221597](https://pubmed.ncbi.nlm.nih.gov/30221597/) and the [original journal article](https://www.nejm.org/doi/full/10.1056/NEJMoa1805819). The [companion report](https://pubmed.ncbi.nlm.nih.gov/30221596/) concerns the same trial. Neither an additional index nor another report of the same trial demonstrates independent replication.

## Repairs and verification

- Both supplied wordings now retain trial, population, endpoint and control. The controller carries the question into direct and counter-evidence searches. Placebo is a control arm, so no second chemical lookup is required.
- Literature records retain up to 12,000 characters. The cited sentence starts at character offset 1,574 in the saved abstract. The prior 1,200-character limit excluded it. Only explicit, labelled trial comparisons can become findings for this supported question form.
- The report distinguishes historical search labels, retrieved quotations, repeated publications, review failures and final decisions. References now include both retrieval stages. Displaying a report no longer appends warnings to the original coverage list.
- After the live capture, additional changes constrained trial search choices and Judge citation counts, preserved comparisons containing `vs.`, recognized explicit random assignment, and rejected directional judgments based solely on rediscovered sources. These changes were tested offline. The live capture still contains the original truncated secondary sentence and failed design check.
- Offline replay screened the ten saved Agent 3 candidates from the original submission against both wordings. Only PMID 30221597 matched the primary comparison in that set. Both comparisons from the rerun were recovered as complete sentences. The stored incomplete Judge response still failed validation.
- Python 3.12 pytest completed with 406 tests and 21 subtests passing. Streamlit AppTest rendered the three saved inputs and the live capture without exceptions. The Edge connector required Node 22.22 or newer and the installed version was 22.15, so direct visual inspection in Edge was unavailable.

## Limits

This is one live integration check. Trial extraction is rule-based and can miss unfamiliar wording, unnamed studies or unstructured abstracts. Unavailable providers and invalid model output remain possible. A domain reviewer must verify the endpoint definition, population, analysis period and interpretation against the full paper. No model configuration, approval threshold or historical decision was changed. No scientific benchmark scores were generated.
