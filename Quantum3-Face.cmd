@echo off
setlocal
set "PYTHONUTF8=1"
set "PY=%~dp0Quantum3_REA\Quantum-3.0.0\.venv\Scripts\python.exe"
if "%~1"=="" (
  echo Drag a photo onto this file to check face candidates.
  pause
  exit /b 0
)
"%PY%" "%~dp0train_face_10q.py" quantum3 --image "%~1"
pause
