@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u evaluate.py
if errorlevel 1 exit /b 1
pause
