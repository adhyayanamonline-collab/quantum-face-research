"""Shared preprocessing and eight-qubit face/non-face classifier."""
import json
from pathlib import Path

import cv2
import numpy as np
import pennylane as qml
import torch

PREPROCESS = "crop-gray-clahe2-grid8-gamma1.2-resize128-v1"


def load_gate(bundle, device="auto"):
    metadata = json.loads((Path(bundle) / "metadata.json").read_text())
    if metadata.get("architecture") in ("torch-vqc8-reupload-z1-v2", "torch-vqc8-local-zmean-v3"):
        from gpu_gate import GPUQuantumGate
        return GPUQuantumGate(bundle, device)
    if device == "cuda":
        raise ValueError("This older PennyLane bundle is CPU-only; use a CUDA-trained bundle")
    return QuantumGate(bundle)


def pixels(crop):
    if crop is None or crop.size == 0:
        raise ValueError("Empty image crop")
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gamma = ((np.arange(256) / 255.0) ** (1 / 1.2) * 255).astype(np.uint8)
    gray = cv2.LUT(gray, gamma)
    return cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA).reshape(-1).astype(np.float32) / 255


class VQC(torch.nn.Module):
    def __init__(self):
        super().__init__()
        device = qml.device("default.qubit", wires=8)

        @qml.qnode(device, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(8), rotation="X")
            qml.StronglyEntanglingLayers(weights, wires=range(8))
            return [qml.expval(qml.PauliZ(i)) for i in range(2)]

        self.qlayer = qml.qnn.TorchLayer(circuit, {"weights": (3, 8, 3)})
        self.fc = torch.nn.Linear(2, 2)

    def forward(self, inputs):
        return self.fc(self.qlayer(inputs))


class MeasurementVQC(torch.nn.Module):
    """Classification comes directly from a qubit measurement; no learned linear head."""
    def __init__(self):
        super().__init__()
        device = qml.device("default.qubit", wires=8)

        @qml.qnode(device, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(8), rotation="X")
            qml.StronglyEntanglingLayers(weights, wires=range(8))
            return [qml.expval(qml.PauliZ(0))]

        self.qlayer = qml.qnn.TorchLayer(circuit, {"weights": (3, 8, 3)})

    def forward(self, inputs):
        face = ((1 - self.qlayer(inputs).reshape(-1)) / 2).clamp(1e-6, 1-1e-6)
        return torch.stack((1-face, face), dim=1).log()


def to_angles(features, mean, components, minimum, maximum):
    if not np.isfinite([minimum, maximum]).all() or maximum <= minimum:
        raise ValueError("Invalid training angle range")
    reduced = (features - mean) @ components.T
    # Preserve the training mapping, including out-of-range held-out values.
    return ((reduced - minimum) / (maximum - minimum) * (2 * np.pi)).astype(np.float32)


class QuantumGate:
    def __init__(self, bundle):
        bundle = Path(bundle)
        self.metadata = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        architecture = self.metadata.get("architecture")
        if self.metadata.get("preprocess") != PREPROCESS or architecture not in ("vqc8x3-z2-linear2-v1", "vqc8x3-z1-measurement-v1"):
            raise ValueError("Incompatible model bundle; use the matching training script")
        with np.load(bundle / "preprocess.npz", allow_pickle=False) as data:
            self.mean = data["mean"].copy()
            self.components = data["components"].copy()
            self.minimum, self.maximum = float(data["minimum"]), float(data["maximum"])
        if self.mean.shape != (16384,) or self.components.shape != (8, 16384):
            raise ValueError("Expected eight-component PCA for 128x128 crops")
        if not np.isfinite(self.mean).all() or not np.isfinite(self.components).all():
            raise ValueError("Non-finite PCA parameters")
        to_angles(self.mean[None], self.mean, self.components, self.minimum, self.maximum)
        self.model = MeasurementVQC() if architecture == "vqc8x3-z1-measurement-v1" else VQC()
        self.model.load_state_dict(torch.load(bundle / "weights.pt", map_location="cpu", weights_only=True))
        self.model.eval()

    def probability(self, crop):
        return float(self.probabilities([crop])[0])

    def probabilities(self, crops, batch_size=32):
        if not crops:
            return np.empty(0, dtype=np.float32)
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        angles = to_angles(np.stack([pixels(crop) for crop in crops]), self.mean, self.components, self.minimum, self.maximum)
        with torch.inference_mode():
            scores = [torch.softmax(self.model(batch), dim=1)[:, 1] for batch in torch.from_numpy(angles).split(batch_size)]
        return torch.cat(scores).numpy()
