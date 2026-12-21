@echo off
setlocal
cd /d "%~dp0"
set "PY=..\ThreeCircuit_Research\.venv\Scripts\python.exe"
for %%S in (train_cnn train_gate tune evaluate videos) do (
  "%PY%" -u %%S.py || exit /b 1
)
