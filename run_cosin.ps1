param(
    [switch]$ProviderPreflight,
    [switch]$CheckRuntime
)

$ErrorActionPreference = 'Stop'
$cosinRoot = $PSScriptRoot
$python = Join-Path $cosinRoot '.venv312\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    Write-Error "COSIN Python environment was not found at '$python'."
    exit 2
}

if ($ProviderPreflight) {
    & $python (Join-Path $cosinRoot 'diagnostics\phase_2a2_provider_preflight.py')
    exit $LASTEXITCODE
}

if ($CheckRuntime) {
    & $python -c "import sys, requests, streamlit; print('Python:', sys.version.split()[0]); print('Requests:', requests.__version__); print('Streamlit:', streamlit.__version__); print('Environment: project .venv312')"
    exit $LASTEXITCODE
}

Write-Host 'Starting COSIN Scientific Drug Research and Evidence Analysis Platform...' -ForegroundColor Cyan
Push-Location $cosinRoot
try {
    & $python -m streamlit run (Join-Path $cosinRoot 'cosin_app.py') --server.fileWatcherType=none --server.port 8501
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
