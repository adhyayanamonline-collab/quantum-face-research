"""
Quantum Circuits and PyTorch Layers for Face Detection and Recognition.
Includes:
- 8-Qubit VQC (Variational Quantum Classifier with Strongly Entangling Layers)
- 10-Qubit QCNN (Quantum Convolutional Neural Network from Quantum v3)
- 8-Qubit Hierarchical QCNN with Haar Wavelet Feature Extraction
"""

import os
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception as e:
    torch = None
    nn = None
    TORCH_AVAILABLE = False
import numpy as np
from typing import Tuple, List

# PennyLane setup with graceful simulator backend resolution
try:
    import pennylane as qml
    PENNYLANE_AVAILABLE = True
    # Priority: lightning.gpu (NVIDIA cuQuantum/CUDA) -> lightning.qubit (C++) -> default.qubit (Python)
    try:
        _test_gpu = qml.device("lightning.gpu", wires=2)
        DEFAULT_BACKEND = "lightning.gpu"
        print("[QuantumDevice] NVIDIA GPU acceleration active (lightning.gpu)!")
    except Exception:
        try:
            _test_dev = qml.device("lightning.qubit", wires=2)
            DEFAULT_BACKEND = "lightning.qubit"
        except Exception:
            DEFAULT_BACKEND = "default.qubit"
except ImportError:
    PENNYLANE_AVAILABLE = False
    DEFAULT_BACKEND = None


# =====================================================================
# 1. Classical 2D Haar Wavelet Transform (Fast multi-scale feature extractor)
# =====================================================================
class ClassicalHaarWavelet:
    """
    Classical 2D Haar Wavelet Decomposition.
    Decomposes an 8x8 patch into 8 multi-resolution features:
    [LL3, LH3, HL3, HH3, LH2_mean, HL2_mean, HH2_mean, energy]
    """
    @staticmethod
    def transform_2d(patch: np.ndarray) -> np.ndarray:
        patch = np.asarray(patch, dtype=np.float32)
        if patch.shape != (8, 8):
            try:
                import cv2
                patch = cv2.resize(patch, (8, 8))
            except Exception:
                from PIL import Image
                pil_im = Image.fromarray(patch.astype(np.uint8))
                patch = np.array(pil_im.resize((8, 8), Image.Resampling.BILINEAR), dtype=np.float32)

        # Level 1: 8x8 -> 4x4
        ll1 = (patch[0::2, 0::2] + patch[0::2, 1::2] + patch[1::2, 0::2] + patch[1::2, 1::2]) / 4.0
        lh1 = (patch[0::2, 0::2] - patch[0::2, 1::2] + patch[1::2, 0::2] - patch[1::2, 1::2]) / 4.0
        hl1 = (patch[0::2, 0::2] + patch[0::2, 1::2] - patch[1::2, 0::2] - patch[1::2, 1::2]) / 4.0
        hh1 = (patch[0::2, 0::2] - patch[0::2, 1::2] - patch[1::2, 0::2] + patch[1::2, 1::2]) / 4.0

        # Level 2: 4x4 -> 2x2 on LL1
        ll2 = (ll1[0::2, 0::2] + ll1[0::2, 1::2] + ll1[1::2, 0::2] + ll1[1::2, 1::2]) / 4.0
        lh2 = (ll1[0::2, 0::2] - ll1[0::2, 1::2] + ll1[1::2, 0::2] - ll1[1::2, 1::2]) / 4.0
        hl2 = (ll1[0::2, 0::2] + ll1[0::2, 1::2] - ll1[1::2, 0::2] - ll1[1::2, 1::2]) / 4.0
        hh2 = (ll1[0::2, 0::2] - ll1[0::2, 1::2] - ll1[1::2, 0::2] + ll1[1::2, 1::2]) / 4.0

        # Level 3: 2x2 -> 1x1 on LL2
        ll3 = (ll2[0, 0] + ll2[0, 1] + ll2[1, 0] + ll2[1, 1]) / 4.0
        lh3 = (ll2[0, 0] - ll2[0, 1] + ll2[1, 0] - ll2[1, 1]) / 4.0
        hl3 = (ll2[0, 0] + ll2[0, 1] - ll2[1, 0] - ll2[1, 1]) / 4.0
        hh3 = (ll2[0, 0] - ll2[0, 1] - ll2[1, 0] + ll2[1, 1]) / 4.0

        features = np.array([
            ll3,
            lh3,
            hl3,
            hh3,
            np.mean(lh2),
            np.mean(hl2),
            np.mean(hh2),
            np.mean(np.abs(hh1))
        ], dtype=np.float32)

        # Scale to [0, pi] for quantum angle encoding
        features = np.clip(features, -1.0, 1.0)
        return (features + 1.0) / 2.0 * np.pi


# =====================================================================
# 2. 8-Qubit VQC Model (User's Variational Quantum Classifier)
# =====================================================================
def create_vqc_model(n_qubits: int = 8, n_layers: int = 3, backend: str = DEFAULT_BACKEND):
    """
    Creates an 8-qubit Variational Quantum Classifier using StronglyEntanglingLayers.
    """
    if not PENNYLANE_AVAILABLE:
        raise RuntimeError("PennyLane is required to instantiate quantum circuits.")

    try:
        dev = qml.device(backend, wires=n_qubits)
    except Exception:
        dev = qml.device("default.qubit", wires=n_qubits)

    diff_method = "adjoint" if backend and "lightning" in backend else "backprop"

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def vqc_circuit(inputs, weights):
        qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
        qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        # Measure Pauli-Z on all 8 qubits for richer representation
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    class VQCClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_qubits = n_qubits
            weight_shapes = {"weights": (n_layers, n_qubits, 3)}
            self.qlayer = qml.qnn.TorchLayer(vqc_circuit, weight_shapes)
            self.fc = nn.Sequential(
                nn.Linear(n_qubits, 32),
                nn.ReLU(),
                nn.Linear(32, 2)  # [P(Non-Face), P(Face)]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            target_device = x.device
            x_cpu = x.cpu()
            q_out = self.qlayer(x_cpu).to(target_device)
            return self.fc(q_out)

    return VQCClassifier()


# =====================================================================
# 3. 10-Qubit QCNN Model (Quantum v3 HQCNN with 25 parameters)
# =====================================================================
def create_qcnn_model(backend: str = DEFAULT_BACKEND):
    """
    Creates the 10-qubit Quantum Convolutional Neural Network from the Quantum project.
    Uses 25 trainable quantum parameters, inter-channel entanglement, and pooling.
    """
    if not PENNYLANE_AVAILABLE:
        raise RuntimeError("PennyLane is required to instantiate quantum circuits.")

    n_qubits = 10
    try:
        dev = qml.device(backend, wires=n_qubits)
    except Exception:
        dev = qml.device("default.qubit", wires=n_qubits)

    diff_method = "adjoint" if backend and "lightning" in backend else "backprop"

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def qcnn_circuit(inputs, weights):
        # 1. Encoding Layer (5 RY + 5 RZ)
        for i in range(5):
            qml.RY(inputs[i], wires=i)
        for i in range(5, 10):
            qml.RZ(inputs[i], wires=i)

        # 2. Quanvolution Layer 1
        qml.IsingYY(weights[0], wires=[0, 1])
        qml.IsingYY(weights[1], wires=[2, 3])
        qml.IsingYY(weights[2], wires=[4, 5])
        qml.CNOT(wires=[1, 2])
        qml.CNOT(wires=[3, 4])
        qml.IsingZZ(weights[3], wires=[0, 1])
        qml.IsingZZ(weights[4], wires=[2, 3])
        qml.IsingZZ(weights[5], wires=[4, 5])

        # 3. UOA Cross-channel ring
        qml.CRX(weights[6], wires=[0, 2])
        qml.CRX(weights[7], wires=[2, 4])
        qml.CRX(weights[8], wires=[4, 0])

        # 4. Pooling Layer 1
        qml.PhaseShift(weights[9], wires=0)
        qml.PhaseShift(weights[10], wires=2)
        qml.PhaseShift(weights[11], wires=4)

        # 5. Quanvolution Layer 2
        qml.U3(weights[12], weights[13], weights[14], wires=0)
        qml.U3(weights[15], weights[16], weights[17], wires=2)
        qml.U3(weights[18], weights[19], weights[20], wires=4)
        qml.IsingYY(weights[21], wires=[0, 2])
        qml.IsingZZ(weights[22], wires=[2, 4])

        # 6. Pooling Layer 2
        qml.PhaseShift(weights[23], wires=0)
        qml.CNOT(wires=[2, 0])
        qml.PhaseShift(weights[24], wires=0)
        qml.CNOT(wires=[4, 0])

        # 7. Measure qubit 0
        return qml.expval(qml.PauliZ(0))

    class QuantumLayerWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.weights = nn.Parameter(torch.randn(25, dtype=torch.float32) * 0.01)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            target_device = x.device
            x_cpu = x.cpu()
            w_cpu = self.weights.cpu() if self.weights.is_cuda else self.weights
            batch_size = x_cpu.shape[0]
            outputs = []
            for i in range(batch_size):
                out = qcnn_circuit(x_cpu[i], w_cpu)
                outputs.append(out)
            return torch.stack(outputs).float().unsqueeze(-1).to(target_device)

    class QCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.qlayer = QuantumLayerWrapper()
            self.fc1 = nn.Linear(1, 512)
            self.leaky_relu = nn.LeakyReLU(0.01)
            self.fc2 = nn.Linear(512, 2)  # [Non-Face (0), Face (1)]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q_out = self.qlayer(x)
            h = self.leaky_relu(self.fc1(q_out))
            return self.fc2(h)

        def extract_features(self, x: torch.Tensor) -> torch.Tensor:
            q_out = self.qlayer(x)
            return self.fc1(q_out)

    return QCNN()
