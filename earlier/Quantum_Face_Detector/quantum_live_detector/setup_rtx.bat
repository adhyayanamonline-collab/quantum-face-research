@echo off
echo ==========================================================
echo   Setting up Quantum Live Detector on NVIDIA RTX Laptop
echo ==========================================================

python -m venv .venv
call .venv\Scripts\activate.bat

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing PyTorch with CUDA 12.1 acceleration...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

echo Installing PennyLane and GPU backends...
pip install pennylane
pip install pennylane-lightning-gpu

echo Installing Vision and Machine Learning packages...
pip install opencv-contrib-python scikit-learn matplotlib seaborn tqdm joblib

echo ==========================================================
echo Setup Completed Successfully!
echo ==========================================================
pause
