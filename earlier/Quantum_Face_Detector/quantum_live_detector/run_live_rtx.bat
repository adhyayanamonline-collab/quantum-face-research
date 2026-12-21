@echo off
echo ==========================================================
echo   Starting Quantum Live Face Detector (Webcam Stream)
echo ==========================================================

call .venv\Scripts\activate.bat

python -m quantum_live_detector.live_detector --model qcnn

pause
