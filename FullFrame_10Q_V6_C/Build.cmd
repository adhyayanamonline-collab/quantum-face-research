@echo off
setlocal
cd /d "%~dp0"
if not exist build mkdir build
if not defined VCToolsInstallDir (
  for /f "usebackq tokens=*" %%v in ("%ProgramFiles(x86)%\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt") do set "VCToolsInstallDir=%ProgramFiles(x86)%\Microsoft Visual Studio\18\BuildTools\VC\Tools\MSVC\%%v"
)
if not defined VCToolsInstallDir goto missing
set "PATH=%VCToolsInstallDir%\bin\Hostx86\x64;%VCToolsInstallDir%\bin\Hostx64\x64;%PATH%"
set "INCLUDE=%VCToolsInstallDir%\include;%INCLUDE%"
set "LIB=%VCToolsInstallDir%\lib\x64;%LIB%"
if defined WindowsSdkDir goto compile
set "INC=%TEMP%\v5sdk\microsoft.windows.sdk.cpp\c\Include\10.0.26100.0"
set "SDKLIB=%TEMP%\v5sdk\microsoft.windows.sdk.cpp.x64\c"
if not exist "%INC%\um\Windows.h" goto missing
set "INCLUDE=%INC%\ucrt;%INC%\shared;%INC%\um;%INC%\winrt;%INCLUDE%"
set "LIB=%SDKLIB%\um\x64;%SDKLIB%\ucrt\x64;%LIB%"
:compile
lib.exe /nologo /machine:x64 /def:src\opencl.def /out:build\OpenCL.lib || exit /b 1
set "FLAGS=/nologo /std:c17 /W3 /O2 /MT /D_CRT_SECURE_NO_WARNINGS /Iinclude /Fo:build\\"
cl.exe %FLAGS% src\train.c src\model.c /Fe:TrainV6.exe /link build\OpenCL.lib || exit /b 1
if /I "%1"=="train" exit /b 0
cl.exe %FLAGS% src\check.c src\cascade.c src\model.c src\image.c /Fe:CheckV6.exe /link build\OpenCL.lib ole32.lib windowscodecs.lib || exit /b 1
cl.exe %FLAGS% /DVIDEO_PROFILE src\main.c src\cascade.c src\model.c src\media.c src\image.c /Fe:V6.exe /link build\OpenCL.lib user32.lib gdi32.lib ole32.lib mf.lib mfplat.lib mfreadwrite.lib mfuuid.lib windowscodecs.lib || exit /b 1
exit /b 0
:missing
echo Use an x64 MSVC developer prompt with Windows SDK, or run Setup-SDK.ps1 with VS 18 Build Tools.
exit /b 1
