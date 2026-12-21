@echo off
setlocal
cd /d "%~dp0"
set "PY=..\ThreeCircuit_Research\.venv\Scripts\python.exe"
for %%S in (check_gpu train videos) do (
  "%PY%" -u %%S.py || exit /b 1
)
