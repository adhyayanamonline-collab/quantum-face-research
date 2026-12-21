@echo off
setlocal
if "%~1"=="" (
  echo Drop an MP4 on this launcher or pass a video path as the first argument.
  pause
  exit /b 1
)
"%~dp0V6.exe" --video %*
if errorlevel 1 (
  pause
  exit /b 1
)

