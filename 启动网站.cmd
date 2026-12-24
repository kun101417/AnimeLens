@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if not exist ".venv\Scripts\uvicorn.exe" ".venv\Scripts\python.exe" -m pip install -r requirements.txt
start "" "http://127.0.0.1:8765"
if exist "data\team_reviews\received-20261205\windows_loopback_acceptance.py" (
  ".venv\Scripts\python.exe" data\team_reviews\received-20261205\windows_loopback_acceptance.py site
) else (
  ".venv\Scripts\python.exe" -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
)
pause
