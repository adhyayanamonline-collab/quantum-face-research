"""Fixed-sample CPU benchmark for the two CHAA face recognition apps on Jetson."""
import glob
import json
import os
import sys
import time
from datetime import datetime, timezone

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.expanduser("~/datasets/celeba_50k")
SAMPLES = sorted(glob.glob(os.path.join(DATA, "*.jpg")))[:100]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def avg_ms(fn, n):
    values = []
    for _ in range(n):
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        values.append((time.perf_counter() - start) * 1000)
    return float(np.mean(values))


def run_classical():
    app = os.path.join(ROOT, "classical_face_recognition")
    sys.path.insert(0, app)
    from app.config import load_config
    from app.preprocessing import enhance_image
    from app.gate import ClassicalFaceGate
    from app.embedder import ClassicalFaceEmbedder

    cfg = load_config()
    gate, embedder = ClassicalFaceGate(cfg), ClassicalFaceEmbedder(cfg)
    imgs = [(p, cv2.imread(p)) for p in SAMPLES]
    imgs = [(p, im) for p, im in imgs if im is not None]
    frame = imgs[0][1]
    h, w = frame.shape[:2]
    enh = enhance_image(frame)
    timings = {
        "enhance_ms": avg_ms(lambda: enhance_image(frame), 30),
        "cnn_plus_pca_gate_ms": avg_ms(lambda: gate.verify_face(enh, (0, 0, w, h)), 30),
        "embedding_ms": avg_ms(lambda: embedder.extract_embedding(frame, (0, 0, w, h)), 30),
    }
    sims = []
    emb_ms = []
    for _, im in imgs:
        h, w = im.shape[:2]
        t = time.perf_counter()
        sims.append(embedder.extract_embedding(im, (0, 0, w, h)))
        emb_ms.append((time.perf_counter() - t) * 1000)
    return {"samples": len(imgs), "timings": timings,
            "embedding_100_images_s": float(sum(emb_ms) / 1000),
            "images_per_second": float(len(emb_ms) / (sum(emb_ms) / 1000)),
            "mean_embedding_norm": float(np.mean([np.linalg.norm(e) for e in sims]))}


def run_vqc_app():
    app = os.path.join(ROOT, "face_recognition_app")
    sys.path.insert(0, app)
    from app.config import load_config
    from app.preprocessing import enhance_image
    from app.gate import FaceGate
    from app.embedder import CustomFaceEmbedder

    cfg = load_config()
    gate, embedder = FaceGate(cfg), CustomFaceEmbedder(cfg)
    p, frame = next((p, cv2.imread(p)) for p in SAMPLES if cv2.imread(p) is not None)
    h, w = frame.shape[:2]
    enh = enhance_image(frame)
    timings = {
        "enhance_ms": avg_ms(lambda: enhance_image(frame), 30),
        "cnn_plus_vqc_gate_ms": avg_ms(lambda: gate.verify_face(enh, (0, 0, w, h)), 10),
        "embedding_ms": avg_ms(lambda: embedder.extract_embedding(frame, (0, 0, w, h)), 30),
    }
    return {"samples": len(SAMPLES), "timings": timings,
            "vqc_enabled": gate.vqc is not None, "embedder_mode": embedder.mode}


if __name__ == "__main__":
    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": "NVIDIA Jetson Xavier NX",
        "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
        "benchmark_device": DEVICE, "dataset": DATA,
        "classical_face_recognition": run_classical(),
    }
    # Isolate app package imports to avoid their identical `app` package names.
    for key in list(sys.modules):
        if key == "app" or key.startswith("app."):
            del sys.modules[key]
    sys.path = [p for p in sys.path if not p.endswith("/classical_face_recognition")]
    result["face_recognition_app"] = run_vqc_app()
    out = os.path.join(ROOT, "BENCHMARK_JETSON.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
