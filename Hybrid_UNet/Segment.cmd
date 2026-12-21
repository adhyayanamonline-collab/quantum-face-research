@echo off
setlocal
if "%~1"=="" (echo Usage: Segment.cmd "path to video" [--no-preview] & exit /b 2)
"%~dp0..\ThreeCircuit_Research\.venv\Scripts\python.exe" -u "%~dp0segment.py" "%~f1" %2
