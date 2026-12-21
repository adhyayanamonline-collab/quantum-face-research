"""
db_creation2.py - Recognition database builder (webcam enrollment or folder enrollment).

Examples:
  python scripts/db_creation2.py --name "Demo" --phone 0000000000 --age 25
  python scripts/db_creation2.py --folder path/to/known_faces
"""
import argparse
import os
import sys
import cv2

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

from app.config import load_config
from app.gate import FaceGate
from app.embedder import SFaceEmbedder
from app.database import FaceDatabase

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def enroll_from_webcam(cfg, gate, embedder, db, name, phone="", age=""):
    samples_needed = int(cfg.get("recognition", {}).get("enroll_samples", 3))
    block_thresh = float(cfg.get("recognition", {}).get("block_threshold", 0.70))
    cam_idx = int(cfg.get("camera", {}).get("webcam_index", 0))

    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam index {cam_idx}.")

    embeddings = []
    print(f"Enrolling '{name}'. Look at the camera and press SPACE {samples_needed} times (q to cancel).")
    try:
        while len(embeddings) < samples_needed:
            ret, frame = cap.read()
            if not ret:
                break

            display = frame.copy()
            enhanced, boxes = gate.detect_candidates(frame)
            best_box = sorted(boxes, key=lambda r: r[2] * r[3], reverse=True)[0] if len(boxes) > 0 else None

            if best_box is not None:
                x, y, w, h = best_box
                is_face, cnn_prob, _ = gate.verify_face(enhanced, best_box)
                color = (0, 220, 0) if is_face else (0, 0, 255)
                cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    display,
                    f"Gate: {'Face' if is_face else 'Non-Face'} ({cnn_prob * 100:.1f}%)",
                    (x, max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                )
            else:
                is_face = False

            cv2.putText(
                display,
                f"Enroll '{name}': {len(embeddings)}/{samples_needed} (SPACE to capture)",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Enroll Face (SPACE to capture, q to quit)", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and best_box is not None and is_face:
                emb = embedder.extract_embedding(frame, best_box)
                embeddings.append(emb)
                print(f"  Captured sample {len(embeddings)}/{samples_needed}")
            elif key == ord("q") or key == 27:
                print("Enrollment cancelled.")
                return
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if len(embeddings) == samples_needed:
        db.enroll(name, embeddings, phone=phone, age=age, block_threshold=block_thresh)
        print(f"Successfully enrolled '{name}'! Total enrolled: {db.count()}")


def enroll_from_folder(cfg, gate, embedder, db, root_folder):
    block_thresh = float(cfg.get("recognition", {}).get("block_threshold", 0.70))
    for person_name in sorted(os.listdir(root_folder)):
        person_dir = os.path.join(root_folder, person_name)
        if not os.path.isdir(person_dir):
            continue
        embs = []
        for fname in sorted(os.listdir(person_dir)):
            if not fname.lower().endswith(IMG_EXT):
                continue
            img = cv2.imread(os.path.join(person_dir, fname))
            if img is None:
                continue
            enhanced, boxes = gate.detect_candidates(img)
            if len(boxes) == 0:
                continue
            best_box = sorted(boxes, key=lambda r: r[2] * r[3], reverse=True)[0]
            is_face, _, _ = gate.verify_face(enhanced, best_box)
            if is_face:
                embs.append(embedder.extract_embedding(img, best_box))
        if embs:
            db.enroll(person_name, embs, block_threshold=block_thresh)
            print(f"Enrolled '{person_name}' with {len(embs)} samples.")
        else:
            print(f"[skip] No valid face images found for '{person_name}'.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", help="Person name for webcam enrollment")
    ap.add_argument("--phone", default="")
    ap.add_argument("--age", default="")
    ap.add_argument("--folder", help="Folder of known_faces/<Person_Name>/*.jpg")
    args = ap.parse_args()

    cfg = load_config()
    gate = FaceGate(cfg)
    embedder = SFaceEmbedder(cfg)
    db = FaceDatabase(cfg)

    if args.folder:
        enroll_from_folder(cfg, gate, embedder, db, args.folder)
    elif args.name:
        enroll_from_webcam(cfg, gate, embedder, db, args.name, args.phone, args.age)
    else:
        ap.error("Provide --name for webcam enrollment or --folder for batch enrollment.")


if __name__ == "__main__":
    main()
