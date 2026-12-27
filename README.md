# COSIN — Scientific Drug Research & Evidence Analysis

COSIN is a five-agent research pipeline with two workflows. It combines deterministic query routing, source retrieval, chemical identity checks, evidence-grounded interpretation, independent literature verification, and a fail-closed scientific assessment.

## Current implementation

| Component | Current status |
|---|---|
| Agent 0 | Deterministically routes queries and extracts entities. Current orchestration has no Agent 0 LLM planner; legacy `COSIN_AGENT0_MODEL` and `COSIN_AGENT0_PLANNER_ENABLED` settings are not consumed. |
| Agent 1 | Retrieves from PubChem, DailyMed, PubMed, Europe PMC, and FDA IID where selected and available. Workflow B can use the ChemLLM tool loop. Direct coverage, KG fallback, and related-work retrieval are tracked separately. |
| Agent 2 | Uses the configured ChemLLM model for evidence-bound claims and a structured scientific summary. Generation is bounded by `COSIN_AGENT2_MAX_TOKENS` (default 2048), with one bounded recovery attempt (default 1024 tokens). |
| Agent 3 | Performs independent PubMed and Europe PMC searches, including a separate counter-evidence path when enabled. A skipped or incomplete path is not treated as a negative finding. |
| Agent 4 | Performs bounded claim-level review. Python-calculated RS/DS and the required source audit remain authoritative; missing prerequisites block approval. |
| Evaluation | A versioned unreviewed query scaffold, metric functions, a dry-run/live runner, and ablation configurations exist. No new expert benchmark results or ablation results are claimed. Dense/hybrid retrieval is not implemented. |

Workflow A uses Agent 0 and Agent 1 only. Workflow B uses Agents 0 through 4 when prerequisites are available. Agent 2 and Agent 3 remain separate roles.

Workflow A recognizes some direct questions about a named target or a drug class. For these questions COSIN searches PubChem, DailyMed, PubMed and Europe PMC and shows which providers supplied the displayed passages. Missing evidence for class membership leaves the question open. The router uses rules, so unfamiliar wording can still be missed. Broad mechanism questions, proposed effects and experimental comparisons can require Workflow B even when phrased as questions. See the [two live lookup checks](reports/routing_validation/VALIDATION.md) for examples and limitations.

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

On Windows, `run_cosin.bat` and `run_cosin.ps1` resolve the repository relative to the launcher, so they can be started from another working directory. Use `--check-runtime` for the batch launcher or `-CheckRuntime` for PowerShell to check the project Python, Requests, and Streamlit versions. Use `--provider-preflight` or `-ProviderPreflight` for one bounded request to each configured public provider; this checks connectivity and response shape only, saves a sanitized report under `reports/phase_2a2_local_validation/`, and does not run a benchmark or local model.

## Model configuration

The defaults are the configured local Ollama models. No model substitution is performed.

```dotenv
OLLAMA_BASE_URL=http://localhost:11434
COSIN_AGENT2_MODEL=hf.co/ceafgnigguh123/ChemLLM-7B-Chat-GGUF:Q4_K_M
COSIN_AGENT4_MODEL=llama3.2:3b
```

Agent 1 and Agent 2 share the configured ChemLLM model through separate serialized sessions. Agent 4 uses the configured Judge model. Agent 0 remains deterministic in the UI and benchmark paths; no Agent 0 model planner is active.

## Tests and evaluation

Some replay and submission tests require the original local evaluation files under `data/processed/evaluations/` and generated submission artifacts. These files are excluded from the code release. Links to raw audit JSON in the validation reports also refer to local files.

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

Agent 1's paracetamol retrieval evaluator no longer uses the obsolete BM25 attribute. Run it with live providers to create a new report and reusable evidence snapshot, or replay a fixed snapshot without network access:

```powershell
python -m agents.evaluate_agent1
python -m agents.evaluate_agent1 --snapshot data/processed/evaluations/agent1/agent1_evidence_snapshot_<id>.json
```

Each invocation writes a unique report under `data/processed/evaluations/agent1/`. The historical `data/processed/agent1_evaluation.json` remains unchanged. Snapshot replay measures the same retrieval/provenance criteria against the captured evidence; it does not assess scientific correctness.

Benchmark predictions keep scientific verdict, administrative decision, final execution status, actual answer approval, abstention, and technical failure as separate fields. Missing gold labels remain `NOT_EVALUABLE`. See `EVALUATION_METHODOLOGY.md` for metric denominators and snapshot schema.

## Scientific limits

Retrieved records are candidates, not proof. Only indexed metadata/abstracts are used unless the source provides more; retrieval alone does not verify a claim. RS (`agent4_alignment_v1`) and DS are deterministic operational measures, not probabilities of truth. COSIN has not been validated as scientifically accurate by the current test suite or by an expert-annotated benchmark.
