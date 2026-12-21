@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u live_street_10q.py
if errorlevel 1 pause

