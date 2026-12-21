@echo off
setlocal
for %%F in ("%~dp0..\New Delhi, Paharganj*.mp4") do (
    if exist "%%~fF" (
        "%~dp0V6.exe" --video "%%~fF" --realtime %*
        if errorlevel 1 (
            pause
            exit /b 1
        )
        exit /b 0
    )
)
echo No New Delhi MP4 found in the parent folder. Drop a video onto Detect-Video.cmd instead.
pause
exit /b 1
