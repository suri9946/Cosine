$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot
$python = Join-Path $projectRoot '.venv312\Scripts\python.exe'
$pytestPackages = Join-Path $HOME 'Miniconda3\Lib\site-packages'
if (-not (Test-Path -LiteralPath $python)) { throw "Project Python not found: $python" }
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
$tempRoot = Join-Path $projectRoot ('reports\phase_2a5_verdict_integrity\launcher_' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $tempRoot | Out-Null
$pytestCode = "import sys;sys.path.append(r'$pytestPackages');import pytest,_pytest.tmpdir;_pytest.tmpdir.cleanup_dead_symlinks=lambda path:None;sys.exit(pytest.main(['tests','-q','-p','no:cacheprovider','--basetemp',r'$tempRoot']))"
Write-Host 'Running the offline automated test suite...'
& $python -c $pytestCode
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
foreach ($case in @('Q001', 'Q003')) {
    Write-Host "Validating $case benchmark dry-run..."
    & $python -m agents.run_research_benchmark --case-id $case
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host 'Checking patch whitespace...'
git diff --check
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host 'Phase 2A.5 offline validation completed. No live provider/model runs were started.'
