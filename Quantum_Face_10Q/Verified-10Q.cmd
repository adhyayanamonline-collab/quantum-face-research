@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u recognize_10q.py
if errorlevel 1 pause

