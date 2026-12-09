# COSIN reproducibility notes

## Environment

- Python 3.12 is the audited runtime.
- Install direct dependencies with `python -m pip install -r requirements.txt`.
- Run local Ollama and install the exact model tags listed in `.env.example`; the application verifies configured model names and does not substitute silently.
- Put provider credentials in a local `.env` copied from `.env.example`. Never include secrets in audit artifacts or source control.

## Commands

```powershell
.\.venv312\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
.\.venv312\Scripts\python.exe -m agents.run_research_benchmark --case-id Q006
.\.venv312\Scripts\python.exe -m agents.run_research_benchmark --execute --case-id Q006 --ablation full_cosin
```

Dry-run mode makes no provider calls and writes no files. Live mode requires an explicit case or limit and writes into a new unique directory under `data/processed/evaluations/`. Each research run also has its own audit JSON under that experiment's `runs/` subdirectory. Historical run files are left untouched.

The live runner records the benchmark dataset ID/status, model tags, ablation configuration, applied Ollama sampler seed, predictions, stage timings, source statuses, and audit paths. It reports metrics as not computed for the current unreviewed dataset. The seed controls local model sampling; it does not freeze external provider data, model builds, runtime kernels, or retrieval results. Record date, model digest, provider state, and dataset hash when producing research results.
