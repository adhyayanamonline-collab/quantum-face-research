"""
benchmark.py - Measures per-stage latency, 25k Recognition DB build time,
unseen detection accuracy (FaceNetCNN + VQC), and SFace pair verification accuracy.
Saves results to results/benchmark_with_vqc.json and results/benchmark_with_vqc.md.
"""
import json
import os
import sys
import time
import tarfile
import pickle
from datetime import datetime, timezone
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE_ROOT = os.path.dirname(APP_ROOT)
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from app.config import load_config
from app.gate import FaceGate
from app.embedder import SFaceEmbedder
from facenet_cnn import DEVICE
import Face_DB2


def benchmark_stage_latencies(gate, embedder, face_files, n=200):
    t_prep, t_cnn, t_pca_vqc, t_sface = [], [], [], []
    for fpath in face_files[:n]:
        img = cv2.imread(fpath)
        if img is None:
            continue

        t0 = time.perf_counter()
        enhanced, boxes = gate.detect_candidates(img)
        t1 = time.perf_counter()
        if len(boxes) == 0:
            continue
        box = sorted(boxes, key=lambda r: r[2] * r[3], reverse=True)[0]
        t_prep.append((t1 - t0) * 1000.0)

        x, y, w, h = box
        roi = cv2.resize(enhanced[y : y + h, x : x + w], Face_DB2.ROI_SIZE, interpolation=cv2.INTER_AREA)
        norm = roi.astype(np.float32) / 255.0

        t0 = time.perf_counter()
        tensor = torch.tensor(norm, dtype=torch.float32, device=DEVICE).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            _ = F.softmax(gate.cnn(tensor), dim=1)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t_cnn.append((time.perf_counter() - t0) * 1000.0)

        if gate.vqc is not None and gate.pca is not None:
            t0 = time.perf_counter()
            feat = gate.pca.transform(norm.reshape(1, -1))
            angles = (1.0 / (1.0 + np.exp(-feat))) * 2.0 * np.pi
            with torch.no_grad():
                _ = F.softmax(gate.vqc(torch.tensor(angles, dtype=torch.float32)), dim=1)
            t_pca_vqc.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = embedder.extract_embedding(img, box)
        t_sface.append((time.perf_counter() - t0) * 1000.0)

    return {
        "n_measured": len(t_cnn),
        "prep_haar_ms": float(np.mean(t_prep)),
        "cnn_gate_ms": float(np.mean(t_cnn)),
        "pca_vqc_gate_ms": float(np.mean(t_pca_vqc)) if t_pca_vqc else 0.0,
        "sface_embed_ms": float(np.mean(t_sface)),
    }


def benchmark_db_build_25k(embedder, roi_face_dir):
    files = [
        os.path.join(roi_face_dir, f)
        for f in sorted(os.listdir(roi_face_dir))
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    ][:25000]
    embs = []
    t0 = time.perf_counter()
    for fpath in tqdm(files, desc="Benchmarking SFace 25k DB build"):
        img = cv2.imread(fpath)
        if img is None:
            continue
        h, w = img.shape[:2]
        embs.append(embedder.extract_embedding(img, (0, 0, w, h)))
    elapsed = time.perf_counter() - t0
    return len(embs), elapsed


def benchmark_unseen_detection_and_verification(gate, embedder, face_files, cifar_tar, thresh=0.363):
    cnn_correct = 0
    vqc_correct = 0
    total_det = 0
    face_embs_a, face_embs_b = [], []

    for fpath in face_files[:500]:
        img = cv2.imread(fpath)
        if img is None:
            continue
        enhanced, boxes = gate.detect_candidates(img)
        if len(boxes) == 0:
            continue
        box = sorted(boxes, key=lambda r: r[2] * r[3], reverse=True)[0]
        is_face, _, vqc_prob = gate.verify_face(enhanced, box)
        cnn_correct += int(is_face)
        if vqc_prob is not None:
            vqc_correct += int(vqc_prob >= gate.threshold)
        total_det += 1

        emb1 = embedder.extract_embedding(img, box)
        x, y, w, h = box
        aug = cv2.convertScaleAbs(img, alpha=1.1, beta=10)
        jbox = (max(0, x + 2), max(0, y + 2), max(10, w - 4), max(10, h - 4))
        emb2 = embedder.extract_embedding(aug, jbox)
        face_embs_a.append(emb1)
        face_embs_b.append(emb2)

    tf = tarfile.open(cifar_tar, "r:gz")
    tb = pickle.load(tf.extractfile("cifar-10-batches-py/test_batch"), encoding="bytes")[b"data"]
    tb = tb.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    for i in range(500):
        bgr = cv2.cvtColor(tb[i], cv2.COLOR_RGB2BGR)
        enh = Face_DB2.enhance_image(bgr)
        h, w = enh.shape
        cs = min(h, w) // 2
        ys, xs = (h - cs) // 2, (w - cs) // 2
        is_face, _, vqc_prob = gate.verify_face(enh, (xs, ys, cs, cs))
        cnn_correct += int(not is_face)
        if vqc_prob is not None:
            vqc_correct += int(vqc_prob < gate.threshold)
        total_det += 1

    n_pairs = len(face_embs_a)
    same_sims = [float(np.dot(face_embs_a[i], face_embs_b[i])) for i in range(n_pairs)]
    diff_sims = [float(np.dot(face_embs_a[i], face_embs_a[(i + 1) % n_pairs])) for i in range(n_pairs)]
    ver_correct = sum(s >= thresh for s in same_sims) + sum(s < thresh for s in diff_sims)
    ver_acc = ver_correct / (2 * n_pairs)

    return {
        "det_samples": total_det,
        "cnn_det_acc": cnn_correct / total_det,
        "vqc_det_acc": (vqc_correct / total_det) if gate.use_vqc else None,
        "ver_pairs": 2 * n_pairs,
        "ver_acc": ver_acc,
        "mean_same_sim": float(np.mean(same_sims)),
        "mean_diff_sim": float(np.mean(diff_sims)),
    }


def save_results(results):
    res_dir = os.path.join(APP_ROOT, "results")
    os.makedirs(res_dir, exist_ok=True)
    json_path = os.path.join(res_dir, "benchmark_with_vqc.json")
    md_path = os.path.join(res_dir, "benchmark_with_vqc.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    lat = results["latency"]
    db = results["db_build_25k"]
    acc = results["accuracy"]
    total_ms = lat["prep_haar_ms"] + lat["cnn_gate_ms"] + lat["pca_vqc_gate_ms"] + lat["sface_embed_ms"]

    md = f"""# Face Recognition Benchmark (with VQC Enabled: `{results['use_vqc']}`)

Generated: `{results['timestamp']}`

## 1. Per-Image Inference Latency ({lat['n_measured']} unseen CelebA images)
| Stage | Latency (ms/img) |
|---|---|
| Enhance + Haar Cascade | {lat['prep_haar_ms']:.2f} ms |
| FaceNetCNN Gate (CUDA) | {lat['cnn_gate_ms']:.2f} ms |
| PCA + VQC 8-Qubit Gate (CPU) | {lat['pca_vqc_gate_ms']:.2f} ms |
| SFace Embedding (CPU) | {lat['sface_embed_ms']:.2f} ms |
| **Total End-to-End** | **{total_ms:.2f} ms** ({1000.0 / total_ms:.1f} FPS) |

## 2. Recognition DB Build (25,000 ROI Faces with SFace)
- **Images processed:** `{db['count']}`
- **Total build time:** `{db['time_s']:.2f} s` (`{db['img_per_s']:.1f} img/s`)

## 3. Unseen Accuracy
- **FaceNetCNN Detection ({acc['det_samples']} unseen imgs):** `{acc['cnn_det_acc'] * 100:.2f}%`
- **VQC 8-Qubit Detection ({acc['det_samples']} unseen imgs):** `{acc['vqc_det_acc'] * 100:.2f}%`
- **SFace Pair Verification ({acc['ver_pairs']} pairs):** `{acc['ver_acc'] * 100:.2f}%` (`same_sim={acc['mean_same_sim']:.3f}`, `diff_sim={acc['mean_diff_sim']:.3f}`)
"""
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    return json_path, md_path


def main():
    cfg = load_config()
    gate = FaceGate(cfg)
    embedder = SFaceEmbedder(cfg)

    celeba_dir = Face_DB2.FACE_DIR
    unseen_faces = [
        os.path.join(celeba_dir, f)
        for f in sorted(os.listdir(celeba_dir))[40000:41000]
        if f.lower().endswith(".jpg")
    ]

    print(f"Running benchmark (use_vqc={gate.use_vqc})...")
    print("1/3 Measuring per-stage latencies (200 unseen CelebA images)...")
    lat = benchmark_stage_latencies(gate, embedder, unseen_faces, n=200)

    print("2/3 Measuring Recognition DB build time (25,000 ROI_faces with SFace)...")
    n_db, db_time = benchmark_db_build_25k(embedder, Face_DB2.ROI_FACE_DIR)

    print("3/3 Measuring unseen detection (CNN + VQC) & SFace pair verification accuracy...")
    cifar_tar = os.path.join(WORKSPACE_ROOT, "cifar-10-python.tar.gz")
    acc = benchmark_unseen_detection_and_verification(
        gate, embedder, unseen_faces[200:], cifar_tar,
        thresh=float(cfg["recognition"]["recognition_threshold"]),
    )

    results = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "use_vqc": gate.use_vqc,
        "latency": lat,
        "db_build_25k": {"count": n_db, "time_s": db_time, "img_per_s": n_db / db_time},
        "accuracy": acc,
    }
    json_path, md_path = save_results(results)

    print("\n" + "=" * 70)
    print("BENCHMARK RESULTS (use_vqc=True)")
    print("=" * 70)
    print(f"Samples timed (per-stage)   : {lat['n_measured']}")
    print(f"  Enhance + Haar            : {lat['prep_haar_ms']:.2f} ms/img")
    print(f"  FaceNetCNN Gate (CUDA)    : {lat['cnn_gate_ms']:.2f} ms/img")
    print(f"  PCA + VQC 8-Qubit (CPU)   : {lat['pca_vqc_gate_ms']:.2f} ms/img")
    print(f"  SFace Embedding (CPU)     : {lat['sface_embed_ms']:.2f} ms/img")
    print(f"Recognition DB build ({n_db}): {db_time:.2f} s ({n_db / db_time:.1f} img/s)")
    print(f"Unseen CNN Detection Acc    : {acc['cnn_det_acc'] * 100:.2f}%")
    if acc["vqc_det_acc"] is not None:
        print(f"Unseen VQC Detection Acc    : {acc['vqc_det_acc'] * 100:.2f}%")
    print(
        f"SFace Pair Verification     : {acc['ver_acc'] * 100:.2f}% "
        f"(same_sim={acc['mean_same_sim']:.3f}, diff_sim={acc['mean_diff_sim']:.3f})"
    )
    print(f"Saved JSON: {json_path}")
    print(f"Saved MD  : {md_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
