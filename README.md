# COSIN — Scientific Drug Research & Evidence Analysis

COSIN is a five-agent research pipeline with two workflows. It combines deterministic query routing, source retrieval, chemical identity checks, evidence-grounded interpretation, independent literature verification, and a fail-closed scientific assessment.

## Current implementation

| Component | Current status |
|---|---|
| Agent 0 | Deterministic routing remains authoritative. Workflow B can add a Pydantic-validated plan with the configured `llama3.2:3b`; model output cannot change workflow, compounds, parent, modification, or position. Workflow A stays deterministic. Invalid or unavailable model output falls back and is recorded. |
| Agent 1 | Retrieves from PubChem, DailyMed, PubMed, Europe PMC, and FDA IID where available. Evidence coverage is distinct from related work and KG fallback. Planners can add only user-grounded related-work concepts. |
| Agent 2 | Uses the configured ChemLLM model for evidence-bound claims and a structured scientific summary. Summary generation has no application word-count or token cap (`num_predict=-1`); the Ollama context window remains finite. |
| Agent 3 | Performs independent PubMed and Europe PMC searches, including a separate counter-evidence path when enabled. A skipped or incomplete path is not treated as a negative finding. |
| Agent 4 | Performs bounded claim-level review. Python-calculated RS/DS and the required source audit remain authoritative; missing prerequisites block approval. |
| Evaluation | A versioned unreviewed query scaffold, metric functions, a dry-run/live runner, and ablation configurations exist. No new expert benchmark results or ablation results are claimed. Dense/hybrid retrieval is not implemented. |

Workflow A uses Agent 0 and Agent 1 only. Workflow B uses Agents 0 through 4 when prerequisites are available. Agent 2 and Agent 3 remain separate roles.

## Install and run

Use Python 3.12. Copy `.env.example` to `.env` and add any private NCBI settings locally. Keep `.env` out of version control.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama serve
.\.venv\Scripts\streamlit.exe run cosin_app.py --server.fileWatcherType=none --server.port 8501
```

The repository's audited environment is also available at `.venv312`:

```powershell
.\.venv312\Scripts\streamlit.exe run cosin_app.py --server.fileWatcherType=none --server.port 8501
```

## Model configuration

The defaults are the configured local Ollama models. No model substitution is performed.

```dotenv
OLLAMA_BASE_URL=http://localhost:11434
COSIN_AGENT0_MODEL=llama3.2:3b
COSIN_AGENT0_PLANNER_ENABLED=true
COSIN_AGENT2_MODEL=hf.co/ceafgnigguh123/ChemLLM-7B-Chat-GGUF:Q4_K_M
COSIN_AGENT4_MODEL=llama3.2:3b
```

Agent 0 model planning is used for Workflow B. The deterministic router still decides Workflow A/B and controls identity and modification fields. Direct `ResearchOrchestrator()` construction defaults Agent 0 planning off for predictable unit tests; the Streamlit application uses the environment setting.

## Tests and evaluation

```powershell
.\.venv312\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

Preview the unreviewed benchmark without making provider calls or writing results:

```powershell
.\.venv312\Scripts\python.exe -m agents.run_research_benchmark --case-id Q006
```

Run one live case into a new, uniquely named directory. Existing run audits are not overwritten:

```powershell
.\.venv312\Scripts\python.exe -m agents.run_research_benchmark --execute --case-id Q006 --ablation full_cosin
```

A live prediction run is not a benchmark score. The current dataset has no expert labels, so metrics stay `NOT_EVALUABLE`. The runner applies the configured shared seed to Ollama sampler options; this does not freeze remote provider results or runtime/model-version differences. Ablation configurations are defined in `data/evaluation/cosin_ablation_matrix_v1.json`; the runner refuses the hybrid-retrieval variant because no such retrieval component exists yet.

## Scientific limits

Retrieved records are candidates, not proof. Only indexed metadata/abstracts are used unless the source provides more; retrieval alone does not verify a claim. RS (`agent4_alignment_v1`) and DS are deterministic operational measures, not probabilities of truth. COSIN has not been validated as scientifically accurate by the current test suite or by an expert-annotated benchmark.
