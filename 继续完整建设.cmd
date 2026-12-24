@echo off
cd /d "%~dp0"
if exist "data\STOP_REQUESTED" del "data\STOP_REQUESTED"
".venv\Scripts\python.exe" -u scripts\quality_upgrade.py
pause
