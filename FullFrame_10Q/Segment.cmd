@echo off
setlocal
if "%~1"=="" (echo Usage: Segment.cmd "video path" & exit /b 2)
"%~dp0..\ThreeCircuit_Research\.venv\Scripts\python.exe" -u "%~dp0live.py" --video "%~f1"
