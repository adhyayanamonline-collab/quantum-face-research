# Quantum Live Video Face Detector

> **Archive note** · See the [setup guide](../../../SETUP.md) for dependencies and excluded files. Run descriptions and results below refer to the original local experiments.

A real-time live video face detection and verification pipeline using Variational Quantum Computing (PennyLane & PyTorch), adapted from the [Quantum](https://github.com/manuvamsi/Quantum) project.

---

## 🌟 Key Features

1. **Live Video Feed**: Direct webcam or video file streaming via OpenCV with real-time HUD and stats.
2. **Dual Quantum Model Architecture**:
   - **10-Qubit QCNN** (Quantum Convolutional Neural Network from Quantum v3): 25 quantum parameters, cross-channel entanglement, UOA CRX rings, and pooling.
   - **8-Qubit VQC** (Variational Quantum Classifier): Enhanced version of the user's circuit with `AngleEmbedding` and `StronglyEntanglingLayers`.
3. **Decoupled Asynchronous Worker**: Background queue ensures smooth 30+ FPS video display without stutters while the quantum simulator executes.
4. **Enhanced Preprocessing**: CLAHE contrast enhancement, gamma brightness correction, and YCrCb skin-tone normalization.
5. **Robust Training Pipeline**: Fixed OOM memory bugs, mini-batch PyTorch DataLoader, and strict prevention of data leakage.

---

## 🚀 Quick Start

### 1. Installation

```bash
cd d:\jetson\quantum_live_detector
pip install -r requirements.txt
```

### 2. Verify System (Headless Test)

```bash
python test_pipeline.py
```

### 3. Run Live Video Detection

```bash
# Using Webcam (default index 0) with 10-qubit QCNN
python -m quantum_live_detector.live_detector

# Using 8-qubit VQC model
python -m quantum_live_detector.live_detector --model vqc

# With CLAHE enhancement preview thumbnail
python -m quantum_live_detector.live_detector --enhance

# On a video file
python -m quantum_live_detector.live_detector --source "path/to/video.mp4"
```

### 4. Interactive Controls During Live Stream

| Key | Action |
| :---: | :--- |
| **`M`** | Toggle active quantum model (`QCNN` ↔ `VQC`) |
| **`E`** | Toggle CLAHE image enhancement preview |
| **`P`** | Pause / resume video stream |
| **`S`** | Capture and save a screenshot snapshot |
| **`Q` / `ESC`** | Exit live detector |

---

## 🏋️ Training the Quantum Models

To train on your custom face/non-face dataset:

```bash
python -m quantum_live_detector.train --face_dir "Dataset25k/faces" --nonface_dir "Dataset25k/nonfaces" --model vqc --epochs 30 --batch_size 32
```
