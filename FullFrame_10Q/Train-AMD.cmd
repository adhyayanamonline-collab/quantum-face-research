@echo off
setlocal
cd /d "%~dp0"
set "PY=..\ThreeCircuit_Research\.venv\Scripts\python.exe"
"%PY%" -u train.py || exit /b 1
copy /y fullframe.pt stage1.pt >nul
"%PY%" -u refine.py || exit /b 1
"%PY%" select_model.py || exit /b 1
"%PY%" check.py
