@echo off
cd /d "%~dp0Quantum-3.0.0"
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" -m app.main
if errorlevel 1 pause
