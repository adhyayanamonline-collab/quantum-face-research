@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u live_gpu.py
if errorlevel 1 pause
