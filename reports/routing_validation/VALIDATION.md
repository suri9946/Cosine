# COSIN routing and retrieval checks

27 December 2026, local Windows environment. These checks cover two authorized live lookups through the project's Python 3.12 environment and interactive execution worker. Times come from each run's `stage_timings_ms.total`. The questions were selected from saved failures.

## What failed

The router missed the named receptor in [the caffeine run](../../data/processed/runs/6a62e5c2e5554d18b3ac1a232e03cd6a.json) and treated [the class question](../../data/processed/runs/a4f9bee6879f4dddb972808f66dcf922.json) as ambiguous. Both entered Workflow B. The caffeine retrieval plan included `caffeine AND adenosine receptors`, but the subsequent model actions omitted required arguments. In both runs, Agent 1 rejected three PubMed calls before execution. Recovery searched by drug name and general negative phrases, losing the requested relationship. Agent 3 reached Europe PMC later. Agent 2 produced no accepted claims and Agent 4 was skipped.

## Two live reruns

| Original question | Saved run | Live rerun | Returned evidence |
|---|---|---|---|
| How does caffeine interact with adenosine receptors? | B, ABSTAIN, 199.260 s | [A, COMPLETED, 21.945 s](live_2e7e4e513527/b85ff1ca390f4cb2bc3bebdfe4c18f40.json) | Verbatim passages with PMIDs 27612937 and 27225921 |
| Is paracetamol a member of the penicillin family of antibiotics? | B, ABSTAIN, 144.020 s | [A, NEEDS_MORE_EVIDENCE, 22.830 s](live_2e7e4e513527/455c4b65deb34695ab2afed31646e14a.json) | PubChem CID 1983 supplied an ATC classification. This did not establish or exclude membership in the requested family. |

Both reruns recorded PubChem, DailyMed, PubMed and Europe PMC as available. FDA IID was outside the scope of both questions. Neither run recorded a technical failure. Workflow A skipped Agents 2 through 4 and used no Ollama inference. No Judge approval was issued.

The literature searches in both indexes used the following expressions in table order.

~~~text
"caffeine" AND ("adenosine receptors" OR "adenosine receptor")
("paracetamol" OR "acetaminophen") AND ("penicillin" OR "penicillins")
~~~

## Repairs and verification

- Agent 0 retains named targets and class terms in supported question forms. A target name can include the name of a ligand without adding a second drug. Proposed effects and experimental questions continue through investigation.
- Agent 1 distinguishes provider availability from a passage that addresses the question. Workflow A shows the actual search and provider counts. A class assignment in a different category alone cannot supply a negative answer.
- In Workflow B, tool selection now requires arguments specific to the selected tool. Recovery checks the planned search and can use the extracted target, endpoint and experimental context in both literature indexes before searching for counter-evidence. Existing budgets and review gates still apply.
- Offline suite with Python 3.12 and pytest under `tests/` passed 385 tests and 21 subtests. Regression cases include missing tool arguments, target names, misleading mentions, partial provider failure, experimental context and missing class evidence.
- Both saved reports rendered with zero Streamlit AppTest exceptions. After tightening the passage filter, an offline check confirmed the displayed excerpts still occurred in the retained records, the cited IDs survived filtering and the statuses were unchanged. The live files preserve the original captures.

## Limits

These are single observations on different workflow paths. They do not estimate typical latency, scientific accuracy or superiority to another model. The router and passage filters use bounded rules and can miss unfamiliar wording or relevant papers. A traceable passage still requires scientific review. Only the two factual lookups ran live. The revised Workflow B tool schema and recovery logic have offline regression coverage only.
