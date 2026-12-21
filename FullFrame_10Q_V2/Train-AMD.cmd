@echo off
setlocal
cd /d "%~dp0"
set "PY=..\ThreeCircuit_Research\.venv\Scripts\python.exe"
"%PY%" -u train.py || exit /b 1
"%PY%" -u calibrate.py || exit /b 1
"%PY%" -u evaluate.py || exit /b 1
