@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv312\Scripts\python.exe" (
  echo COSIN project Python was not found. Expected .venv312\Scripts\python.exe
  pause
  exit /b 2
)
echo COSIN DEMONSTRATION
 echo 1. LIVE RESEARCH uses configured Ollama models and external providers.
 echo 2. SAVED EXPERIMENT REPLAY uses historical records and works offline.
echo The app opens with the saved replay/dashboard choices in its navigation.
"%~dp0.venv312\Scripts\python.exe" -m streamlit run "%~dp0cosin_app.py" --server.headless false
if errorlevel 1 (
  echo Streamlit exited with an error. Saved offline HTML dashboard: FINAL_SUBMISSION\03_DASHBOARD\index.html
  pause
)
