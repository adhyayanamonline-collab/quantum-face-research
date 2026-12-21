@echo off
setlocal
cd /d "%~dp0"
"..\ThreeCircuit_Research\.venv\Scripts\python.exe" -u live.py %*
if errorlevel 1 pause
