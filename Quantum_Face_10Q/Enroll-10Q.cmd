@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u recognize_10q.py --enroll
if errorlevel 1 pause
