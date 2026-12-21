import os
import sys
import time
import cv2

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

from app.config import load_config
from app.gate import FaceGate
from app.embedder import SFaceEmbedder
from app.database import FaceDatabase
from app.events import EventStore


def run_kiosk():
    cfg = load_config()
    cam_cfg = cfg.get("camera", {})
    rec_cfg = cfg.get("recognition", {})
    thresh = float(rec_cfg.get("recognition_threshold", 0.363))

    print("Loading FaceGate, SFaceEmbedder, FaceDatabase, EventStore...")
    gate = FaceGate(cfg)
    embedder = SFaceEmbedder(cfg)
    db = FaceDatabase(cfg)
    events = EventStore(cfg)
    print(f"Ready! Enrolled identities: {db.count()} | SFace threshold: {thresh}")
    print("Press 'q' or 'ESC' to quit.")

    cap = cv2.VideoCapture(int(cam_cfg.get("webcam_index", 0)))
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check camera.webcam_index in config.yaml.")

    last_log_time = 0.0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            enhanced, boxes = gate.detect_candidates(frame)
            for box in boxes:
                x, y, w, h = box
                is_face, cnn_prob, vqc_prob = gate.verify_face(enhanced, box)

                if not is_face:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.putText(
                        frame,
                        f"Non-Face ({cnn_prob * 100:.1f}%)",
                        (x, max(25, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                    )
                    continue

                emb = embedder.extract_embedding(frame, box)
                name, score = db.match(emb, threshold=thresh)
                allowed = name != "Unknown"
                color = (0, 220, 0) if allowed else (0, 200, 255)
                status = (
                    f"ACCESS ALLOWED - {name} ({score:.2f})"
                    if allowed
                    else f"UNKNOWN ({score:.2f})"
                )

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame,
                    status,
                    (x, max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                )

                now = time.time()
                if now - last_log_time >= 2.0:
                    events.log(
                        "ALLOWED" if allowed else "DENIED",
                        name,
                        score,
                        cnn_prob,
                        vqc_prob,
                    )
                    last_log_time = now

            cv2.putText(
                frame,
                f"Enrolled: {db.count()} | Press 'q' to quit",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Face Recognition Kiosk (Custom FaceNetCNN + VQC)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_kiosk()
