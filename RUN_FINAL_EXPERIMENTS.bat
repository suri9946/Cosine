@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv312\Scripts\python.exe" (
  echo Missing COSIN project Python: .venv312\Scripts\python.exe
  pause
  exit /b 2
)
if not defined COSIN_RUN_MODE set "COSIN_RUN_MODE=LIVE"
if not defined COSIN_EXPERIMENT_HOURS set "COSIN_EXPERIMENT_HOURS=4"
echo COSIN final experiment runner
 echo Mode: %COSIN_RUN_MODE%
 echo Budget: %COSIN_EXPERIMENT_HOURS% hours (runner clamps to 4-6 hours)
echo Historical results are generated before any live pilot.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0RUN_FINAL_EXPERIMENTS.ps1"
set "RUN_EXIT=%ERRORLEVEL%"
if exist "%~dp0FINAL_SUBMISSION\03_DASHBOARD\index.html" start "COSIN Results Dashboard" "%~dp0FINAL_SUBMISSION\03_DASHBOARD\index.html"
if not "%RUN_EXIT%"=="0" pause
exit /b %RUN_EXIT%
