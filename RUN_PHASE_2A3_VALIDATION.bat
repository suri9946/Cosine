@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv312\Scripts\python.exe" (
  echo ERROR: .venv312\Scripts\python.exe was not found.
  exit /b 2
)
if /I "%~1"=="Q001" goto run_case
if /I "%~1"=="Q003" goto run_case
echo Usage: RUN_PHASE_2A3_VALIDATION.bat Q001^|Q003
echo Runs one explicitly selected existing case with current configured models.
exit /b 2

:run_case
if not exist "reports\phase_2a3_reliability" mkdir "reports\phase_2a3_reliability"
set "DIAGNOSTIC_LOG=reports\phase_2a3_reliability\windows_live_%RANDOM%_%RANDOM%.jsonl"
echo Starting %~1 with current configuration. Sanitized progress: %DIAGNOSTIC_LOG%
".venv312\Scripts\python.exe" -m agents.run_research_benchmark --case-id "%~1" --ablation full_cosin --execute --progress-log "%DIAGNOSTIC_LOG%"
exit /b %ERRORLEVEL%
