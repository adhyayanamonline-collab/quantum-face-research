@echo off
title Multi-Person Quantum Face Detector (Pure Desktop GUI)
echo ======================================================================
echo   Launching Pure Python Desktop Multi-Person Quantum Face Detector
echo   Hardware Acceleration: NVIDIA GeForce RTX 3050 Laptop GPU
echo   Framework: Pure Python Tkinter GUI (Zero Web / Zero Browser)
echo   Tracking: Dynamic Multi-Person Bounding Boxes
echo   Audio: Silent Mode (No Voice)
echo ======================================================================
echo.

cd /d "%~dp0"
python quantum_live_desktop_pure.py

pause
