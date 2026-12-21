@echo off
echo ==========================================================
echo   Starting Quantum Face Detector Training on RTX GPU
echo ==========================================================

if exist .venv\Scripts\activate.bat (
    call .venv\Scripts\activate.bat
)

python -m quantum_live_detector.train_scratch ^
    --celeba "archive (2).zip" ^
    --cifar "cifar-10-python.tar.gz" ^
    --model vqc ^
    --total_samples 25000 ^
    --epochs 30 ^
    --batch_size 64

pause
