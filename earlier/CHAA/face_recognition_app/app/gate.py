import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from app.config import resolve_path
from app.preprocessing import enhance_image, ROI_SIZE
from app.runtime_models import FaceNetCNN, DEVICE


def _nms(boxes, scores, iou_thresh=0.35):
    """Pure-NumPy Non-Maximum Suppression for (x, y, w, h) boxes."""
    if len(boxes) == 0:
        return []
    b = np.asarray(boxes, dtype=np.float32)
    s = np.asarray(scores, dtype=np.float32)
    x1, y1 = b[:, 0], b[:, 1]
    x2, y2 = x1 + b[:, 2], y1 + b[:, 3]
    areas = b[:, 2] * b[:, 3]
    order = s.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thresh]
    return [boxes[k] for k in keep]


class FaceGate:
    """YuNet face proposals followed by trained FaceNetCNN and optional VQC scoring."""

    def __init__(self, cfg):
        gate_cfg = cfg.get("gate", {})
        paths_cfg = cfg.get("paths", {})
        self.threshold = float(gate_cfg.get("classify_threshold", 0.50))
        self.use_vqc = bool(gate_cfg.get("use_vqc", False))
        self.gpu_runtime = os.environ.get('CHAA_GPU', '0') == '1' or bool(gate_cfg.get("gpu_runtime", False))
        if self.gpu_runtime and not torch.cuda.is_available():
            raise RuntimeError('GPU runtime requested but CUDA is unavailable')
        self.yunet_threshold = float(gate_cfg.get("yunet_score_threshold", 0.75))
        self.detector_max_dim = int(gate_cfg.get("face_detector_max_dim", 960))

        detector_path = resolve_path(paths_cfg.get(
            "face_detector", "models/face_detection_yunet_2023mar.onnx"
        ))
        if not os.path.exists(detector_path):
            raise FileNotFoundError(f"YuNet face detector not found: {detector_path}")
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("This OpenCV build does not include FaceDetectorYN/YuNet support")
        if self.gpu_runtime:
            from app.trt_detector import CudaYuNet
            self.detector = CudaYuNet(resolve_path('models/yunet_gpu.engine'), self.yunet_threshold)
        else:
            self.detector = cv2.FaceDetectorYN.create(
                detector_path, "", (320, 320), self.yunet_threshold, 0.30, 200
            )

        facenet_path = resolve_path(paths_cfg["facenet_weights"])
        if not os.path.exists(facenet_path):
            raise FileNotFoundError(f"FaceNetCNN weights not found: {facenet_path}")

        self.cnn = FaceNetCNN(num_classes=2).to(DEVICE)
        self.cnn.load_state_dict(
            torch.load(facenet_path, map_location=DEVICE)
        )
        self.cnn.eval()

        self.vqc = None
        self.pca = None
        if self.use_vqc:
            vqc_path = resolve_path(paths_cfg["vqc_weights"])
            pca_path = resolve_path(paths_cfg["pca_model"])
            if os.path.exists(vqc_path) and os.path.exists(pca_path):
                if self.gpu_runtime:
                    from app.cuda_vqc import load_trained_vqc
                    params = np.load(resolve_path('models/pca_gpu.npz'))
                    self.pca = {k: torch.as_tensor(params[k], dtype=torch.float32, device=DEVICE)
                                for k in ('mean', 'components')}
                    self.vqc = load_trained_vqc(vqc_path, DEVICE)
                else:
                    import joblib
                    from Face_DB2 import VQC
                    self.pca = joblib.load(pca_path)
                    self.vqc = VQC()
                    self.vqc.load_state_dict(torch.load(vqc_path, map_location='cpu'))
                self.vqc.eval()
        print(f'CNN: {next(self.cnn.parameters()).device}; VQC: '
              f'{next(self.vqc.parameters()).device if self.vqc else "disabled"}; '
              f'detector: {"TensorRT CUDA" if self.gpu_runtime else "OpenCV CPU"}', flush=True)

    def detect_candidates(self, frame_bgr):
        """
        Use YuNet to propose one box per face, then let FaceNetCNN and optional VQC
        score those proposals. This avoids emitting hundreds of overlapping windows.
        Returns (enhanced_gray, boxes).
        """
        enhanced = enhance_image(frame_bgr)
        if self.gpu_runtime:
            return enhanced, self.detector.detect(frame_bgr)
        h_img, w_img = frame_bgr.shape[:2]
        scale = min(1.0, self.detector_max_dim / float(max(h_img, w_img)))
        if scale < 1.0:
            work = cv2.resize(
                frame_bgr,
                (max(1, int(round(w_img * scale))), max(1, int(round(h_img * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            work = frame_bgr

        h_work, w_work = work.shape[:2]
        self.detector.setInputSize((w_work, h_work))
        _, detections = self.detector.detect(work)
        if detections is None:
            return enhanced, []

        min_side = max(24, int(min(h_work, w_work) * 0.06))
        boxes = []
        for row in detections:
            x, y, w, h = map(float, row[:4])
            score = float(row[-1])
            if score < self.yunet_threshold or w < min_side or h < min_side:
                continue
            x0 = max(0, int(x / scale))
            y0 = max(0, int(y / scale))
            x1 = min(w_img, int((x + w) / scale))
            y1 = min(h_img, int((y + h) / scale))
            if x1 > x0 and y1 > y0:
                boxes.append((x0, y0, x1 - x0, y1 - y0))
        return enhanced, boxes

    def verify_face(self, enhanced_gray, box):
        """Return (is_face, cnn_face_prob, vqc_face_prob_or_None) for a candidate box."""
        x, y, w, h = box
        roi = enhanced_gray[y : y + h, x : x + w]
        resized = cv2.resize(roi, ROI_SIZE, interpolation=cv2.INTER_AREA)
        norm = resized.astype(np.float32) / 255.0

        tensor = torch.tensor(norm, dtype=torch.float32, device=DEVICE).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            probs = F.softmax(self.cnn(tensor), dim=1)[0].cpu().numpy()
        cnn_prob = float(probs[1])

        vqc_prob = None
        if self.vqc is not None and self.pca is not None:
            if self.gpu_runtime:
                feat = (tensor.flatten(1) - self.pca['mean']) @ self.pca['components'].T
                angles = torch.sigmoid(feat) * (2.0 * np.pi)
                with torch.no_grad():
                    vqc_prob = float(F.softmax(self.vqc(angles), dim=1)[0, 1].item())
                return cnn_prob >= self.threshold, cnn_prob, vqc_prob
            feat = self.pca.transform(norm.reshape(1, -1))
            angles = (1.0 / (1.0 + np.exp(-feat))) * 2.0 * np.pi
            with torch.no_grad():
                vqc_probs = F.softmax(
                    self.vqc(torch.tensor(angles, dtype=torch.float32)), dim=1
                )[0].numpy()
            vqc_prob = float(vqc_probs[1])

        return cnn_prob >= self.threshold, cnn_prob, vqc_prob
