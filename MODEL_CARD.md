# COSIN local model configuration card

## Models and roles

| Component | Configured model | Current use |
|---|---|---|
| Agent 0 | None | Deterministic routing and query extraction; no LLM planner is active. |
| Agent 1 | `COSIN_AGENT2_MODEL` (default `hf.co/ceafgnigguh123/ChemLLM-7B-Chat-GGUF:Q4_K_M`) | Optional Workflow B tool-using retrieval loop. |
| Agent 2 | `COSIN_AGENT2_MODEL` (same shared Ollama runtime as Agent 1) | Evidence-bound summary and claim draft, without retrieval tools. |
| Agent 4 | `COSIN_AGENT4_MODEL` (default `llama3.2:3b`) | Bounded claim-level review; Python validates outcomes and computes RS/DS. |

`OLLAMA_BASE_URL` configures the endpoint. The configured model tags are not silently substituted. Legacy `COSIN_AGENT0_MODEL` and `COSIN_AGENT0_PLANNER_ENABLED` values are not read by current orchestration.

## Generation and safeguards

- Agent 0 performs no model generation.
- Agent 1 and Agent 2 use separate serialized sessions on the shared ChemLLM runtime. Agent 2's output cap is `COSIN_AGENT2_MAX_TOKENS` (default 2048); one recovery request uses `COSIN_AGENT2_RECOVERY_MAX_TOKENS` (default 1024). The configured Ollama context window is finite.
- Agent 4 uses temperature 0, claim-bounded requests, bounded generation and one repair attempt; deterministic score calculation and mandatory evidence audit remain authoritative.

## Verification status and limitations

The 2026-12-09 model-availability checks documented in older reports are historical runtime observations. They do not establish current model availability, scientific reasoning quality, or benchmark performance. The current research dataset has no expert labels. Model quantization, finite context windows, source-selection limitations, and prompt sensitivity remain relevant constraints.
