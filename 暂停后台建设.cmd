@echo off
cd /d "%~dp0"
echo pause>"data\STOP_REQUESTED"
echo Pause requested. The current download or batch will finish safely.
pause
