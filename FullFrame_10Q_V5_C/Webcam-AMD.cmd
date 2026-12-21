@echo off
setlocal
"%~dp0V5.exe" %*
if errorlevel 1 (
  pause
  exit /b 1
)
