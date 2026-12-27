@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv312\Scripts\python.exe" (
  echo Missing .venv312 Python environment.
  exit /b 2
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0RUN_PHASE_2A5_VALIDATION.ps1"
exit /b %ERRORLEVEL%
