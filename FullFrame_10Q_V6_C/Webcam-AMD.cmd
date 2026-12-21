@echo off
setlocal
"%~dp0V6.exe" %*
if errorlevel 1 (
  pause
  exit /b 1
)

