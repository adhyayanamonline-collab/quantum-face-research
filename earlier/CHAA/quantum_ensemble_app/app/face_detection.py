"""YuNet face detection shared by the live view and recognition engine."""

import cv2

from app.config import abspath


class FaceDetector:
    def __init__(self, cfg):
        path = abspath(cfg, "models/face_detection_yunet_2023mar.onnx")
        self.model = cv2.FaceDetectorYN.create(path, "", (320, 320),
                                               score_threshold=0.9,
                                               nms_threshold=0.3,
                                               top_k=100)

    def detect_faces(self, image):
        h, w = image.shape[:2]
        self.model.setInputSize((w, h))
        _, faces = self.model.detect(image)
        if faces is None:
            return []
        boxes = []
        for face in faces:
            x, y, bw, bh = (int(round(v)) for v in face[:4])
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w, x + bw), min(h, y + bh)
            if x2 - x1 >= 20 and y2 - y1 >= 20:
                boxes.append((x1, y1, x2 - x1, y2 - y1))
        return boxes
