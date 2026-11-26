@echo off
setlocal
cd /d "%~dp0backend"
set "RUN_PY=python"
if exist "..\.venv\Scripts\python.exe" set "RUN_PY=..\.venv\Scripts\python.exe"
echo Video analizi: http://127.0.0.1:8766/analysis
"%RUN_PY%" -m uvicorn app.main:app --host 127.0.0.1 --port 8766
if errorlevel 1 pause
