@echo off
setlocal
set "COSIN_ROOT=%~dp0"
set "COSIN_PYTHON=%COSIN_ROOT%.venv312\Scripts\python.exe"

if not exist "%COSIN_PYTHON%" (
  echo COSIN Python environment was not found at "%COSIN_PYTHON%".
  exit /b 2
)

if /I "%~1"=="--provider-preflight" (
  "%COSIN_PYTHON%" "%COSIN_ROOT%diagnostics\phase_2a2_provider_preflight.py"
  exit /b %ERRORLEVEL%
)

if /I "%~1"=="--check-runtime" (
  "%COSIN_PYTHON%" -c "import sys, requests, streamlit; print('Python:', sys.version.split()[0]); print('Requests:', requests.__version__); print('Streamlit:', streamlit.__version__); print('Environment: project .venv312')"
  exit /b %ERRORLEVEL%
)

pushd "%COSIN_ROOT%"
echo Starting COSIN Scientific Drug Research and Evidence Analysis Platform...
"%COSIN_PYTHON%" -m streamlit run "%COSIN_ROOT%cosin_app.py" --server.fileWatcherType=none --server.port 8501
set "COSIN_EXIT=%ERRORLEVEL%"
popd
exit /b %COSIN_EXIT%
