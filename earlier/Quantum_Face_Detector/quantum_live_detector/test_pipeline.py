"""
Automated component and pipeline tests for Quantum Live Detector.
Runs headless without requiring a webcam or GPU.
"""

import sys
import os
import numpy as np
try:
    import torch
    TORCH_AVAILABLE = True
except Exception as e:
    TORCH_AVAILABLE = False
    print(f"  [Note] PyTorch DLL load exception on Python 3.14: {e}")

# Ensure package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantum_live_detector.preprocessing import ImageEnhancer, QuantumEncoder
from quantum_live_detector.face_detector import HaarFaceDetector
from quantum_live_detector.quantum_circuits import (
    ClassicalHaarWavelet,
    create_vqc_model,
    create_qcnn_model,
    PENNYLANE_AVAILABLE
)


def run_tests():
    print("=" * 60)
    print("  RUNNING QUANTUM LIVE DETECTOR VERIFICATION SUITE")
    print("=" * 60)

    # Test 1: Image Enhancement
    print("\n[1/5] Testing Image Enhancer...")
    enhancer = ImageEnhancer()
    fake_img = (np.random.rand(100, 100, 3) * 255).astype(np.uint8)
    enhanced = enhancer.enhance(fake_img)
    assert enhanced.shape == fake_img.shape, f"Shape mismatch: {enhanced.shape}"
    print("  ✓ Image Enhancer (CLAHE + Gamma + Skin Tone) passed.")

    # Test 2: Haar Wavelet
    print("\n[2/5] Testing Classical 2D Haar Wavelet...")
    patch = np.zeros((8, 8), dtype=np.float32)
    patch[:4, :4] = 1.0
    features = ClassicalHaarWavelet.transform_2d(patch)
    assert len(features) == 8, f"Expected 8 features, got {len(features)}"
    assert np.all(features >= 0) and np.all(features <= np.pi), "Features outside [0, pi]"
    print(f"  ✓ 2D Haar Wavelet passed (Features: {features[:3]}...)")

    # Test 3: Face Detector
    print("\n[3/5] Testing Multi-Backend Face Detector...")
    detector = HaarFaceDetector()
    assert detector.backend is not None, "Detector backend could not be initialized."
    # Detect on synthetic frame
    faces = detector.detect(fake_img)
    print(f"  ✓ Face Detector initialized successfully (Backend: {detector.backend}, Detected on noise: {len(faces)}).")

    # Test 4: Quantum Circuits
    if not PENNYLANE_AVAILABLE or not TORCH_AVAILABLE:
        print("\n  [INFO] PennyLane or PyTorch backend is not active in this Python environment. Quantum tests skipped.")
        print("\n" + "=" * 60)
        print("  BASE PIPELINE TESTS PASSED (PREPROCESSING, HAAR WAVELET, DETECTION OK)!")
        print("=" * 60)
        return

    print("\n[4/5] Testing 8-Qubit VQC Model Forward Pass...")
    vqc = create_vqc_model(n_qubits=8)
    vqc.eval()
    dummy_input = torch.tensor(np.random.uniform(0, np.pi, (2, 8)), dtype=torch.float32)
    with torch.no_grad():
        vqc_out = vqc(dummy_input)
    assert vqc_out.shape == (2, 2), f"Expected shape (2, 2), got {vqc_out.shape}"
    probs = torch.softmax(vqc_out, dim=1)
    print(f"  ✓ 8-Qubit VQC passed. Output probabilities: {probs.numpy()}")

    print("\n[5/5] Testing 10-Qubit QCNN Model Forward Pass...")
    qcnn = create_qcnn_model()
    qcnn.eval()
    dummy_qcnn = torch.tensor(np.random.uniform(0, np.pi, (1, 10)), dtype=torch.float32)
    with torch.no_grad():
        qcnn_out = qcnn(dummy_qcnn)
    assert qcnn_out.shape == (1, 2), f"Expected shape (1, 2), got {qcnn_out.shape}"
    qcnn_probs = torch.softmax(qcnn_out, dim=1)
    print(f"  ✓ 10-Qubit QCNN passed. Output probabilities: {qcnn_probs.numpy()}")

    print("\n" + "=" * 60)
    print("  ALL TESTS PASSED SUCCESSFULLY! PIPELINE READY.")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
