@echo off
setlocal
if "%~1"=="" (
  "%~dp0.venv\Scripts\python.exe" -u "%~dp0run_video_10q.py"
) else (
  "%~dp0.venv\Scripts\python.exe" -u "%~dp0run_video_10q.py" --input "%~f1"
)
if errorlevel 1 (
  pause
  exit /b 1
)
