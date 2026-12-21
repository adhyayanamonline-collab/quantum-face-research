"""
Quantum Live Face Detection & Verification Package.
"""

from .config import AppConfig, default_config
from .preprocessing import ImageEnhancer, QuantumEncoder
try:
    from .face_detector import HaarFaceDetector
except Exception:
    HaarFaceDetector = None
from .quantum_circuits import create_vqc_model, create_qcnn_model, ClassicalHaarWavelet
try:
    from .live_detector import LiveQuantumDetector
except Exception:
    LiveQuantumDetector = None

__all__ = [
    "AppConfig",
    "default_config",
    "ImageEnhancer",
    "QuantumEncoder",
    "HaarFaceDetector",
    "create_vqc_model",
    "create_qcnn_model",
    "ClassicalHaarWavelet",
    "LiveQuantumDetector",
]
