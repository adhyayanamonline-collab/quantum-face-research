@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u face_camera.py
if errorlevel 1 pause


