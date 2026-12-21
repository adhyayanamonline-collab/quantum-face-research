import os
import cv2
import torch
import torch.nn.functional as F
import numpy as np

from Face_DB2 import enhance_image, face_cascade, ROI_SIZE
from facenet_cnn import FaceNetCNN, DEVICE

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "outputs", "facenet_face_model_roi.pth")


def predict_roi(model, gray_roi):
    """Run FaceNetCNN inference on a single grayscale ROI."""
    resized = cv2.resize(gray_roi, ROI_SIZE, interpolation=cv2.INTER_AREA)
    tensor = torch.tensor(
        resized.astype(np.float32) / 255.0, dtype=torch.float32, device=DEVICE
    ).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)[0].cpu().numpy()
    pred = int(np.argmax(probs))
    conf = float(probs[pred]) * 100.0
    return pred, conf


def run_live_camera(camera_index=0):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Trained model not found at: {MODEL_PATH}")

    model = FaceNetCNN(num_classes=2).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()
    print(f"Loaded FaceNetCNN on {DEVICE}. Opening camera {camera_index}...")
    print("Press 'q' or 'ESC' to quit.")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from camera.")
                break

            enhanced = enhance_image(frame)
            faces = face_cascade.detectMultiScale(
                enhanced,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )

            if len(faces) > 0:
                for (x, y, w, h) in faces:
                    roi = enhanced[y:y + h, x:x + w]
                    pred, conf = predict_roi(model, roi)
                    label = f"{'Face' if pred == 1 else 'Non-Face'} ({conf:.1f}%)"
                    color = (0, 220, 0) if pred == 1 else (0, 0, 255)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(
                        frame,
                        label,
                        (x, max(25, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2,
                    )
            else:
                # Test center ROI when no Haar face candidate is detected
                h, w = enhanced.shape
                cs = min(h, w) // 2
                ys, xs = (h - cs) // 2, (w - cs) // 2
                roi = enhanced[ys:ys + cs, xs:xs + cs]
                pred, conf = predict_roi(model, roi)
                label = f"Center ROI: {'Face' if pred == 1 else 'Non-Face'} ({conf:.1f}%)"
                color = (0, 220, 0) if pred == 1 else (255, 165, 0)
                cv2.rectangle(frame, (xs, ys), (xs + cs, ys + cs), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (xs, max(25, ys - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )

            cv2.imshow("FaceNet CNN - Live Camera Test (Press q to quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_live_camera(0)
