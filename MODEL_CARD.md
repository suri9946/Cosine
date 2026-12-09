# COSIN local model configuration card

## Models and roles

| Agent | Configured model | Use |
|---|---|---|
| Agent 0 | `llama3.2:3b` | Workflow B query planning. Deterministic routing and explicit identity/modification fields remain authoritative. |
| Agent 2 | `hf.co/ceafgnigguh123/ChemLLM-7B-Chat-GGUF:Q4_K_M` | Evidence-bound scientific summary and claim draft. The application imposes no summary word/token cap; Ollama context is finite. |
| Agent 4 | `llama3.2:3b` | Bounded claim-level review. Python validates outcomes and computes RS/DS. |

Models are configured through `COSIN_AGENT0_MODEL`, `COSIN_AGENT2_MODEL`, and `COSIN_AGENT4_MODEL`; Ollama endpoint is `OLLAMA_BASE_URL`. The implementation does not silently substitute a different model.

## Generation and safeguards

- Agent 0: temperature 0, 2,048 context, 512 generated tokens, at most two structured-output attempts, Pydantic validation, query-span checks, deterministic fallback.
- Agent 2: temperature 0, 6,144 context, `num_predict=-1` for summary generation, bounded evidence selection and one controlled recovery attempt. Claim/evidence validation is separate from summary length.
- Agent 4: temperature 0, claim-bounded requests, bounded generation and one repair attempt; deterministic score calculation and mandatory evidence audit remain authoritative.

## Verification status and limitations

On 2026-12-09 both configured model IDs were present in local Ollama and returned schema-constrained JSON in a short integration check. This does not establish scientific reasoning quality or benchmark performance. No expert-labelled evaluation or calibration has been completed. Model quantization, finite context windows, source-selection limitations, and prompt sensitivity remain relevant constraints.
