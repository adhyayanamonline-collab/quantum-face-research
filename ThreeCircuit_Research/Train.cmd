@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u prepare.py || exit /b 1
".venv\Scripts\python.exe" -u train.py || exit /b 1
".venv\Scripts\python.exe" -u evaluate.py || exit /b 1
pause
