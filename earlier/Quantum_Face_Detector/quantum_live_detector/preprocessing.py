"""
Image enhancement, ROI extraction, and classical-to-quantum feature encoding.
Matches the Quantum v3 and user enhancement pipeline.
"""

import os
try:
    import cv2
    CV2_AVAILABLE = True
except Exception:
    cv2 = None
    CV2_AVAILABLE = False

try:
    from PIL import Image, ImageOps
    PIL_AVAILABLE = True
except Exception:
    Image = None
    ImageOps = None
    PIL_AVAILABLE = False

import numpy as np
try:
    import torch
except Exception:
    torch = None
try:
    import joblib
except ImportError:
    import pickle as joblib
from typing import Tuple, Optional
try:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    PCA = None
    StandardScaler = None
    SKLEARN_AVAILABLE = False


class ImageEnhancer:
    """
    Applies photometric normalization: Grayscale/Color CLAHE + Gamma Correction + Skin Tone.
    """
    def __init__(self, clip_limit: float = 2.0, grid_size: Tuple[int, int] = (8, 8), gamma: float = 1.2):
        self.clip_limit = clip_limit
        self.grid_size = grid_size
        self.gamma = gamma
        if CV2_AVAILABLE:
            self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        else:
            self.clahe = None
        self._build_gamma_table()

    def _build_gamma_table(self):
        inv_gamma = 1.0 / self.gamma
        self.gamma_table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")

    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        if CV2_AVAILABLE and self.clahe is not None:
            if len(image.shape) == 2:
                return self.clahe.apply(image)
            # Apply CLAHE to L-channel in LAB color space to preserve color balance
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        elif PIL_AVAILABLE:
            pil_img = Image.fromarray(image)
            autocontrast_img = ImageOps.autocontrast(pil_img, cutoff=2)
            return np.array(autocontrast_img)
        return image

    def apply_gamma(self, image: np.ndarray) -> np.ndarray:
        return self.gamma_table[image]

    def normalize_skin_tone(self, image: np.ndarray) -> np.ndarray:
        """Equalizes Y channel in YCrCb color space for skin tone invariance."""
        if len(image.shape) == 2:
            return image
        if CV2_AVAILABLE:
            ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
            ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
            return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        else:
            # Per-channel histogram equalization
            img = image.copy()
            for c in range(min(3, img.shape[2])):
                hist, bins = np.histogram(img[:, :, c].flatten(), 256, [0, 256])
                cdf = hist.cumsum()
                cdf_m = np.ma.masked_equal(cdf, 0)
                if cdf_m.max() > cdf_m.min():
                    cdf_m = (cdf_m - cdf_m.min()) * 255 / (cdf_m.max() - cdf_m.min())
                cdf = np.ma.filled(cdf_m, 0).astype('uint8')
                img[:, :, c] = cdf[img[:, :, c]]
            return img

    def enhance(self, image: np.ndarray, include_skin_norm: bool = True) -> np.ndarray:
        """Runs the full enhancement pipeline."""
        enhanced = self.apply_clahe(image)
        enhanced = self.apply_gamma(enhanced)
        if include_skin_norm and len(image.shape) == 3:
            enhanced = self.normalize_skin_tone(enhanced)
        return enhanced


class QuantumEncoder:
    """
    Dimensionality reduction (PCA) and normalization into quantum rotation angles.
    Accelerated via PyTorch on CUDA without external C-extensions.
    """
    def __init__(self, n_components: int = 10, pca_path: Optional[str] = None, scaler_path: Optional[str] = None):
        self.n_components = n_components
        self.mean = None
        self.components = None
        self.scale_mean = None
        self.scale_std = None
        self.device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        
        if pca_path and scaler_path:
            self.load(pca_path, scaler_path)

    def load(self, pca_path: str, scaler_path: str) -> bool:
        if os.path.exists(pca_path):
            try:
                data = torch.load(pca_path, map_location=self.device)
                if isinstance(data, dict):
                    self.mean = data.get("mean")
                    self.components = data.get("components")
                    self.scale_mean = data.get("scale_mean")
                    self.scale_std = data.get("scale_std")
                    self.n_components = self.components.shape[1] if self.components is not None else self.n_components
                    return True
            except Exception as e:
                print(f"[QuantumEncoder] Error loading models: {e}")
        return False

    def save(self, pca_path: str, scaler_path: str = None):
        os.makedirs(os.path.dirname(os.path.abspath(pca_path)), exist_ok=True)
        data = {
            "mean": self.mean.cpu() if self.mean is not None else None,
            "components": self.components.cpu() if self.components is not None else None,
            "scale_mean": self.scale_mean.cpu() if self.scale_mean is not None else None,
            "scale_std": self.scale_std.cpu() if self.scale_std is not None else None,
            "n_components": self.n_components
        }
        torch.save(data, pca_path)
        if scaler_path:
            torch.save(data, scaler_path)

    def fit(self, X: np.ndarray):
        """
        Fits PCA and StandardScaler on flattened training ROIs using PyTorch GPU acceleration.
        X shape: (n_samples, feature_dim)
        """
        X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
        self.mean = torch.mean(X_t, dim=0, keepdim=True)
        X_centered = X_t - self.mean
        U, S, V = torch.pca_lowrank(X_centered, q=self.n_components)
        self.components = V[:, :self.n_components]  # (feature_dim, n_components)
        X_pca = torch.matmul(X_centered, self.components)
        self.scale_mean = torch.mean(X_pca, dim=0, keepdim=True)
        self.scale_std = torch.std(X_pca, dim=0, keepdim=True) + 1e-7
        return self

    def transform(self, feature_vector: np.ndarray) -> np.ndarray:
        """
        Transforms flat features into PCA-reduced and scaled angles in [0, pi].
        Args:
            feature_vector: (features,) or (N, features)
        Returns:
            (n_components,) or (N, n_components) array of angles in [0, pi]
        """
        is_1d = feature_vector.ndim == 1
        X_t = torch.tensor(feature_vector, dtype=torch.float32, device=self.device)
        if is_1d:
            X_t = X_t.unsqueeze(0)

        if self.mean is None or self.components is None:
            # Fallback uniform projection if not fitted
            step = max(1, X_t.shape[1] // self.n_components)
            sampled = X_t[:, ::step][:, :self.n_components]
            if sampled.shape[1] < self.n_components:
                pad = torch.zeros(sampled.shape[0], self.n_components - sampled.shape[1], device=self.device)
                sampled = torch.cat([sampled, pad], dim=1)
            angles = torch.clamp(sampled * np.pi, 0.0, np.pi)
            res = angles.cpu().numpy()
            return res[0] if is_1d else res

        X_centered = X_t - self.mean.to(self.device)
        X_pca = torch.matmul(X_centered, self.components.to(self.device))
        X_scaled = (X_pca - self.scale_mean.to(self.device)) / self.scale_std.to(self.device)

        # Scale to [0, pi] via clipping [-3, 3]
        X_clipped = torch.clamp(X_scaled, -3.0, 3.0)
        X_angles = (X_clipped + 3.0) / 6.0 * np.pi
        res = X_angles.cpu().numpy()

        return res[0] if is_1d else res

    @staticmethod
    def encode_ry_rz(angles: np.ndarray) -> np.ndarray:
        """Normalizes and clips angles into [0, pi]."""
        return np.clip(angles, 0.0, np.pi)
