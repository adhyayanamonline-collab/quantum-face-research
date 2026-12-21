"""
test_video.py - Run the face_recognition_app pipeline (Haar + FaceNetCNN + VQC + SFace)
on a video file, save an annotated MP4, and print detection/throughput statistics.
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to input video file")
    ap.add_argument(
        "--out",
        default=os.path.join(APP_ROOT, "results", "video_annotated.mp4"),
        help="Path to output annotated MP4",
    )
    ap.add_argument("--max-frames", type=int, default=300, help="Max frames to process (0 = all)")
    ap.add_argument("--start-sec", type=float, default=0.0, help="Start timestamp in seconds")
    ap.add_argument("--show", action="store_true", help="Display live preview window")
    args = ap.parse_args()

    cfg = load_config()
    thresh = float(cfg.get("recognition", {}).get("recognition_threshold", 0.363))
    gate = FaceGate(cfg)
    embedder = SFaceEmbedder(cfg)
    db = FaceDatabase(cfg)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if args.start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start_sec * 1000.0)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    writer = cv2.VideoWriter(
        args.out,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    frames_processed = 0
    haar_candidates = 0
    cnn_confirmed = 0
    cnn_rejected = 0
    vqc_confirmed = 0

    print(
        f"Video: {width}x{height} @ {fps:.2f} FPS ({total_video_frames} total frames) | "
        f"use_vqc={gate.use_vqc} | enrolled={db.count()}"
    )

    t_start = time.perf_counter()
    try:
        while True:
            if args.max_frames > 0 and frames_processed >= args.max_frames:
                break
            ret, frame = cap.read()
            if not ret:
                break

            enhanced, boxes = gate.detect_candidates(frame)
            haar_candidates += len(boxes)

            for box in boxes:
                x, y, w, h = box
                is_face, cnn_prob, vqc_prob = gate.verify_face(enhanced, box)

                if not is_face:
                    cnn_rejected += 1
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.putText(
                        frame,
                        f"Rejected ({cnn_prob * 100:.0f}%)",
                        (x, max(20, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        1,
                    )
                    continue

                cnn_confirmed += 1
                if vqc_prob is not None and vqc_prob >= gate.threshold:
                    vqc_confirmed += 1

                emb = embedder.extract_embedding(frame, box)
                name, score = db.match(emb, threshold=thresh)
                allowed = name != "Unknown"
                color = (0, 220, 0) if allowed else (0, 200, 255)
                label = f"{name} ({score:.2f})" if allowed else f"Face ({cnn_prob * 100:.0f}%)"
                if vqc_prob is not None:
                    label += f" | VQC:{vqc_prob * 100:.0f}%"

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (x, max(20, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

            frames_processed += 1
            elapsed = time.perf_counter() - t_start
            proc_fps = frames_processed / elapsed if elapsed > 0 else 0.0
            cv2.putText(
                frame,
                f"Frame {frames_processed} | Proc FPS: {proc_fps:.1f} | Faces: {cnn_confirmed} | Rejected: {cnn_rejected}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            writer.write(frame)

            if args.show:
                cv2.imshow("Video Test (Press q to quit)", frame)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    finally:
        cap.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    total_time = time.perf_counter() - t_start
    print("\n" + "=" * 70)
    print("VIDEO TEST RESULTS")
    print("=" * 70)
    print(f"Frames processed       : {frames_processed} in {total_time:.2f} s ({frames_processed / total_time:.2f} FPS)")
    print(f"Haar candidates found  : {haar_candidates}")
    print(f"FaceNetCNN confirmed   : {cnn_confirmed}")
    print(f"FaceNetCNN rejected    : {cnn_rejected} (Haar false positives filtered)")
    if gate.use_vqc:
        print(f"VQC also confirmed     : {vqc_confirmed} / {cnn_confirmed}")
    print(f"Annotated video saved  : {args.out}")
    print("=" * 70)


if __name__ == "__main__":
    main()
