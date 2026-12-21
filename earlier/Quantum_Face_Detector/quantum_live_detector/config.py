"""
Configuration for Quantum Live Face Detector.
Provides presets for camera capture, preprocessing, quantum circuits, and inference.
"""

import os
from dataclasses import dataclass, field
from typing import Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
VENDOR_MODELS_DIR = MODELS_DIR


@dataclass
class PreprocessingConfig:
    # Image enhancement parameters
    clahe_clip_limit: float = 2.0
    clahe_grid_size: Tuple[int, int] = (8, 8)
    gamma: float = 1.2
    normalize_skin: bool = True
    
    # ROI dimensions for classification
    classification_roi_size: Tuple[int, int] = (16, 16)  # 16x16x3 = 768 dims for PCA
    recognition_roi_size: Tuple[int, int] = (64, 64)      # For Haar wavelet embedding


@dataclass
class QuantumConfig:
    # Circuit parameters
    vqc_qubits: int = 8             # 8-qubit Strongly Entangling VQC
    qcnn_qubits: int = 10           # 10-qubit HQCNN
    
    # Simulation backend: 'lightning.qubit' (C++ fast) or 'default.qubit' (pure python)
    backend: str = "lightning.qubit"
    fallback_backend: str = "default.qubit"
    
    # Classification threshold: above this probability, region is verified as a face
    face_threshold: float = 0.50
    
    # Model paths
    vqc_weights_path: str = os.path.join(MODELS_DIR, "vqc_face_model.pth")
    vqc_pca_path: str = os.path.join(MODELS_DIR, "pca_vqc_8q.pkl")
    vqc_scaler_path: str = os.path.join(MODELS_DIR, "scaler_vqc_8q.pkl")
    
    # Quantum v3 QCNN weights
    qcnn_weights_path: str = os.path.join(VENDOR_MODELS_DIR, "qcnn_classifier.pth")
    qcnn_pca_path: str = os.path.join(VENDOR_MODELS_DIR, "pca_model.pkl")
    qcnn_scaler_path: str = os.path.join(VENDOR_MODELS_DIR, "scaler.pkl")


@dataclass
class CameraConfig:
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    fps: int = 30
    
    # Performance tuning for real-time video
    # Quantum inference runs every N frames or asynchronously in a worker thread
    async_quantum: bool = True
    quantum_every_n_frames: int = 3
    
    # Haar cascade scale settings
    haar_scale_factor: float = 1.1
    haar_min_neighbors: int = 5
    haar_min_size: Tuple[int, int] = (40, 40)


@dataclass
class AppConfig:
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    quantum: QuantumConfig = field(default_factory=QuantumConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    active_model: str = "qcnn"  # 'qcnn' (10-qubit) or 'vqc' (8-qubit)


default_config = AppConfig()
