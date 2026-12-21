@echo off
cd /d "%~dp0"
set "PY=..\ThreeCircuit_Research\.venv\Scripts\python.exe"
if not exist Sydney.npy "%PY%" sample.py || exit /b 1
if not exist Bangalore.npy "%PY%" sample.py Bangalore || exit /b 1
if not exist New_Delhi.npy "%PY%" sample.py "New Delhi" || exit /b 1
"%PY%" render.py
