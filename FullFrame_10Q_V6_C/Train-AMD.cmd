@echo off
setlocal
cd /d "%~dp0"
if not exist TrainV6.exe call Build.cmd train
if not exist TrainV6.exe exit /b 1
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0Prepare-Data.ps1" || exit /b 1
TrainV6.exe
exit /b %errorlevel%
