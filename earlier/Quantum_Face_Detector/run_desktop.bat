@echo off
title Multi-Person Quantum Face Detector (RTX 3050 GPU)
echo ======================================================================
echo   Launching Standalone Multi-Person Quantum Face Detector
echo   Hardware Acceleration: NVIDIA GeForce RTX 3050 Laptop GPU
echo   Mode: Standalone Native Python Window (No Local Web Server)
echo   Tracking: Dynamic Multi-Person Face Bounding Boxes
echo   Audio: Silent Mode (No Voice)
echo ======================================================================
echo.

cd /d "%~dp0"
python quantum_live_desktop.py

pause
