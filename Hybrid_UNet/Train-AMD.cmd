@echo off
cd /d "%~dp0"
set "PY=..\ThreeCircuit_Research\.venv\Scripts\python.exe"
if not exist data.npz "%PY%" prepare.py || exit /b 1
"%PY%" -u model.py || exit /b 1
"%PY%" check.py || exit /b 1
call Test-Videos.cmd
