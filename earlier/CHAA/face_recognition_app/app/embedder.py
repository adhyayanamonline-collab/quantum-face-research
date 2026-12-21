import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.config import resolve_path
from app.preprocessing import enhance_image, ROI_SIZE
from app.runtime_models import FaceNetCNN, InceptionBlock, DEVICE


class FaceNetIdentityNet(nn.Module):
    """128-D L2-normalized identity embedder sharing the FaceNetCNN Inception backbone."""

    def __init__(self, embedding_dim=128):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.inception1 = InceptionBlock(64, 32, 48, 64, 8, 16, 16)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.inception2 = InceptionBlock(128, 64, 64, 96, 16, 32, 32)
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Linear(224, embedding_dim)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.inception1(x)
        x = self.pool(x)
        x = self.inception2(x)
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        emb = self.proj(x)
        return F.normalize(emb, p=2, dim=1)


class CustomFaceEmbedder:
    """
    Stage 2 Identity Embedder using ONLY your own trained FaceNetCNN (zero pretrained models).
    Uses models/facenet_identity.pth if trained via scripts/train_identity.py;
    otherwise extracts 128-D penultimate features from outputs/facenet_face_model_roi.pth.
    """

    def __init__(self, cfg):
        paths_cfg = cfg.get("paths", {})
        id_path = resolve_path(paths_cfg.get("identity_weights", "models/facenet_identity.pth"))
        gate_path = resolve_path(paths_cfg["facenet_weights"])

        if os.path.exists(id_path):
            self.mode = "identity"
            self.model = FaceNetIdentityNet(embedding_dim=128).to(DEVICE)
            self.model.load_state_dict(
                torch.load(id_path, map_location=DEVICE)
            )
        else:
            self.mode = "facenet_cnn_features"
            self.model = FaceNetCNN(num_classes=2).to(DEVICE)
            self.model.load_state_dict(
                torch.load(gate_path, map_location=DEVICE)
            )
        self.model.eval()

    def extract_embedding(self, frame_bgr, box):
        """Crop candidate face, enhance, and extract a 128-D L2-normalized vector."""
        x, y, w, h = box
        h_img, w_img = frame_bgr.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w_img, x + w), min(h_img, y + h)
        face_crop = frame_bgr[y1:y2, x1:x2]

        enhanced = enhance_image(face_crop)
        resized = cv2.resize(enhanced, ROI_SIZE, interpolation=cv2.INTER_AREA)
        tensor = (
            torch.tensor(resized.astype(np.float32) / 255.0, dtype=torch.float32, device=DEVICE)
            .unsqueeze(0)
            .unsqueeze(0)
        )

        with torch.no_grad():
            if self.mode == "identity":
                emb = self.model(tensor)[0].cpu().numpy()
            else:
                m = self.model
                feat = m.global_avg_pool(
                    m.inception2(m.pool(m.inception1(m.conv2(m.conv1(tensor)))))
                )
                feat = feat.view(feat.size(0), -1)
                # Penultimate 128-D layer: classifier[1] (Linear(224 -> 128)) + ReLU
                emb_128 = F.relu(m.classifier[1](feat))
                emb = F.normalize(emb_128, p=2, dim=1)[0].cpu().numpy()

        return emb.astype(np.float32)


# Backwards-compatible alias
SFaceEmbedder = CustomFaceEmbedder
