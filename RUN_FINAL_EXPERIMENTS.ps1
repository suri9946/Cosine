$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot
$python = Join-Path $projectRoot '.venv312\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "Missing project Python: $python" }
$mode = if ($env:COSIN_RUN_MODE) { $env:COSIN_RUN_MODE.ToUpperInvariant() } else { 'LIVE' }
$hours = if ($env:COSIN_EXPERIMENT_HOURS) { [double]$env:COSIN_EXPERIMENT_HOURS } else { 4 }
if ($hours -lt 4 -or $hours -gt 6) { throw 'COSIN_EXPERIMENT_HOURS must be between 4 and 6.' }
Write-Host 'Step 1/2: generating historical reports, workbook, charts and offline dashboard.'
& $python -m agents.build_final_submission
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Step 2/2: running $mode pilot for up to $hours hours. B1/B2/B6 are prioritized and each case is a matched sequential block."
$runnerArgs = @('-m','agents.run_final_experiments','--mode',$mode,'--hours',[string]$hours)
if ($env:COSIN_EXPERIMENT_RESUME) { $runnerArgs += @('--resume',$env:COSIN_EXPERIMENT_RESUME) }
if ($env:COSIN_INCLUDE_ABLATIONS -eq '1') { $runnerArgs += '--include-ablations' }
& $python @runnerArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host 'Pilot finished or stopped at its configured time budget. Checkpoint and incremental CSV are preserved under data\processed\evaluations.'
