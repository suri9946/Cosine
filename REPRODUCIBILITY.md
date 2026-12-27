# Reproducibility

## Environment and run records

Use Python 3.12 and the declared packages in `requirements.txt`; Ollama weights are managed outside pip. Keep provider credentials local and exclude secrets from experiment records.

`agents.run_research_benchmark` creates a new unique directory per execution and stores `predictions.json`, `experiment_config.json`, and one raw audit JSON per case. Metadata includes:

- Git commit hash, dirty-worktree flag, deterministic source snapshot SHA-256, Python/runtime and platform details, direct dependency declared and installed versions.
- Model identifiers, configured random seeds, prompt/tool/scoring versions, and explicit digest availability. Model digests are `NOT_QUERIED` unless supplied by a future capture method.
- Dataset SHA-256, experiment flags, provider statuses and timings, hardware machine/processor/logical CPU count, execution duration, raw agent predictions, and stage error details/log fields.

GPU details are marked `NOT_QUERIED` in this Phase 1 implementation. Hardware and runtime metadata do not freeze external providers, model weights/builds, operating-system kernels, or network responses. Per-case provider availability is recorded in the prediction/audit data.

## Fixed Agent 1 evidence replay

Run `python -m agents.evaluate_agent1` to capture current live evidence into a uniquely named report and `cosin.agent1-evidence-snapshot.v1` JSON snapshot. Replay that snapshot with:

```powershell
python -m agents.evaluate_agent1 --snapshot <path-to-snapshot.json>
```

Snapshot evaluation validates the benchmark ID and exact case IDs, makes no provider calls, and records the snapshot checksum. The snapshot retains raw returned evidence, assessment status, direct-candidate count, provider statuses/timings, and adapter errors so retrieval, expected-term, and traceability checks use the same captured state. Snapshot replay does not establish scientific correctness.

## Commands

```powershell
.\.venv312\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
.\.venv312\Scripts\python.exe -m agents.run_research_benchmark --case-id Q006
.\.venv312\Scripts\python.exe -m agents.run_research_benchmark --execute --case-id Q006 --ablation full_cosin
```

Dry-run benchmark mode makes no provider calls and writes no results. Live benchmark mode requires an explicit case or limit and preserves every output directory. The shared seed controls configured local sampler options only; it does not make provider results deterministic. No large-scale live experiment is authorized in Phase 1.
