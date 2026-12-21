"""
Face detection module supporting:
1. OpenCV CascadeClassifier (Haar Cascade - OpenCV 4.x / Jetson)
2. OpenCV FaceDetectorYN (YuNet - OpenCV 5.x)
3. Center-crop Fallback Detector
Ensures full compatibility across OpenCV versions and platforms.
"""

import os
import urllib.request
import cv2
import numpy as np
from typing import List, Tuple, Optional

YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


class HaarFaceDetector:
    """
    Multi-backend face detector that works across OpenCV 4.x and OpenCV 5.x.
    """
    def __init__(self, scale_factor: float = 1.1, min_neighbors: int = 5, min_size: Tuple[int, int] = (40, 40)):
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.backend = None
        self.cascade = None
        self.yunet = None
        self._init_detector()

    def _init_detector(self):
        # 1. Try OpenCV 4.x CascadeClassifier
        if hasattr(cv2, "CascadeClassifier"):
            candidate_paths = [
                os.path.join(getattr(cv2.data, "haarcascades", ""), "haarcascade_frontalface_default.xml"),
                "haarcascade_frontalface_default.xml",
                os.path.join(os.path.dirname(__file__), "haarcascade_frontalface_default.xml"),
                "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"
            ]
            for p in candidate_paths:
                if p and os.path.exists(p):
                    clf = cv2.CascadeClassifier(p)
                    if not clf.empty():
                        self.cascade = clf
                        self.backend = "cascade"
                        return

            if hasattr(cv2.data, "haarcascades"):
                self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
                if not self.cascade.empty():
                    self.backend = "cascade"
                    return

        # 2. Try OpenCV 5.x FaceDetectorYN
        if hasattr(cv2, "FaceDetectorYN"):
            yunet_path = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
            if not os.path.exists(yunet_path):
                try:
                    os.makedirs(MODELS_DIR, exist_ok=True)
                    print(f"[FaceDetector] Downloading lightweight YuNet model (~230KB) to {yunet_path}...")
                    urllib.request.urlretrieve(YUNET_URL, yunet_path)
                except Exception as e:
                    print(f"[FaceDetector] Could not download YuNet: {e}")

            if os.path.exists(yunet_path):
                try:
                    self.yunet = cv2.FaceDetectorYN_create(
                        yunet_path, "", (320, 320), 0.6, 0.3, 5000
                    )
                    self.backend = "yunet"
                    return
                except Exception as e:
                    print(f"[FaceDetector] YuNet init failed: {e}")

        # 3. Fallback
        self.backend = "center_fallback"
        print("[FaceDetector] Running in center-crop heuristic fallback mode.")

    def detect(self, frame_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detects faces in frame.
        Returns list of bounding boxes: [(x, y, w, h), ...]
        """
        if frame_bgr is None:
            return []

        h, w = frame_bgr.shape[:2]

        # Mode A: Haar Cascade
        if self.backend == "cascade" and self.cascade is not None and not self.cascade.empty():
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if len(frame_bgr.shape) == 3 else frame_bgr
            gray = cv2.equalizeHist(gray)
            faces = self.cascade.detectMultiScale(
                gray,
                scaleFactor=self.scale_factor,
                minNeighbors=self.min_neighbors,
                minSize=self.min_size,
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]

        # Mode B: YuNet (OpenCV 5)
        if self.backend == "yunet" and self.yunet is not None:
            self.yunet.setInputSize((w, h))
            _, detections = self.yunet.detect(frame_bgr)
            faces = []
            if detections is not None:
                for det in detections:
                    fx, fy, fw, fh = det[0:4].astype(int)
                    conf = det[-1]
                    if conf > 0.5:
                        faces.append((int(fx), int(fy), int(fw), int(fh)))
            return faces

        # Mode C: Fallback Center Crop
        cx, cy = w // 2, h // 2
        size = min(w, h) // 2
        return [(max(0, cx - size // 2), max(0, cy - size // 2), size, size)]

    def extract_roi(self, frame_bgr: np.ndarray, bbox: Tuple[int, int, int, int], target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        Extracts cropped face ROI from bounding box with boundary safety.
        """
        h_frame, w_frame = frame_bgr.shape[:2]
        x, y, w, h = bbox
        
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w_frame, x + w)
        y2 = min(h_frame, y + h)

        roi = frame_bgr[y1:y2, x1:x2]

        if target_size and roi.size > 0:
            roi = cv2.resize(roi, target_size, interpolation=cv2.INTER_AREA)

        return roi
