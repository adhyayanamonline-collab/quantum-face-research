"""
Evaluate the newly trained Quantum VQC model on test images from CelebA and CIFAR-10.
Computes Accuracy, Precision, Recall, Confusion Matrix, and inference speed on GPU.
"""

import os
import sys
import time
import zipfile
import tarfile
import pickle
import io
import numpy as np
import torch
from PIL import Image

# Ensure package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantum_live_detector.preprocessing import ImageEnhancer, QuantumEncoder
from quantum_live_detector.quantum_circuits import create_vqc_model

def evaluate_model(
    celeba_zip: str = "archive (2).zip",
    cifar_tar: str = "cifar-10-python.tar.gz",
    model_path: str = "quantum_live_detector/models/vqc_classifier_scratch.pth",
    pca_path: str = "quantum_live_detector/models/pca_vqc_scratch.pkl",
    scaler_path: str = "quantum_live_detector/models/scaler_vqc_scratch.pkl",
    n_test_samples: int = 200
):
    print("=" * 65)
    print("     TESTING TRAINED QUANTUM VQC MODEL ON REAL TEST SAMPLES")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Hardware] Compute Device: {device}")
    if torch.cuda.is_available():
        print(f"[Hardware] GPU: {torch.cuda.get_device_name(0)}")

    # 1. Load PCA and Scaler
    print(f"\n[1/4] Loading Quantum Encoder ({pca_path})...")
    encoder = QuantumEncoder(n_components=8)
    if not encoder.load(pca_path, scaler_path):
        raise FileNotFoundError(f"Could not load PCA model from {pca_path}")
    print("  [OK] Encoder loaded successfully.")

    # 2. Instantiate and load Model
    print(f"\n[2/4] Loading Trained Model Weights ({model_path})...")
    model = create_vqc_model(n_qubits=8)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    print("  [OK] Quantum model loaded onto GPU successfully.")

    # 3. Stream Test Samples
    enhancer = ImageEnhancer()
    half = n_test_samples // 2
    print(f"\n[3/4] Streaming {n_test_samples} fresh test samples ({half} faces, {half} non-faces)...")

    # Load faces from the END of CelebA archive to ensure zero overlap with training samples
    faces = []
    with zipfile.ZipFile(celeba_zip, 'r') as z:
        names = [n for n in z.namelist() if n.lower().endswith(('.jpg', '.png'))]
        # Use samples from the end of the archive (e.g. index 50000 onwards)
        test_names = names[50000:50000 + half] if len(names) > 50000 + half else names[-half:]
        for name in test_names:
            data = z.read(name)
            pil_img = Image.open(io.BytesIO(data)).convert("RGB")
            img = np.array(pil_img)
            h, w = img.shape[:2]
            cy, cx = h // 2, w // 2
            crop_size = int(min(h, w) * 0.75)
            crop = img[cy - crop_size//2 : cy + crop_size//2, cx - crop_size//2 : cx + crop_size//2]
            enhanced = enhancer.enhance(crop)
            resized = np.array(Image.fromarray(enhanced).resize((16, 16), Image.Resampling.BILINEAR))
            faces.append(resized.flatten().astype(np.float32) / 255.0)

    # Load non-faces from test_batch or batch 5 of CIFAR-10
    nonfaces = []
    with tarfile.open(cifar_tar, 'r:gz') as t:
        test_member = None
        for m in t.getmembers():
            if 'test_batch' in m.name:
                test_member = m
                break
        if test_member is None:
            # Fallback to last batch
            for m in t.getmembers():
                if 'data_batch_5' in m.name:
                    test_member = m
                    break
        if test_member:
            f = t.extractfile(test_member)
            batch = pickle.load(f, encoding='bytes')
            raw = batch[b'data']
            for i in range(min(half, len(raw))):
                img_flat = raw[i]
                r = img_flat[0:1024].reshape(32, 32)
                g = img_flat[1024:2048].reshape(32, 32)
                b = img_flat[2048:3072].reshape(32, 32)
                rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
                enhanced = enhancer.enhance(rgb)
                resized = np.array(Image.fromarray(enhanced).resize((16, 16), Image.Resampling.BILINEAR))
                nonfaces.append(resized.flatten().astype(np.float32) / 255.0)

    X_test = np.concatenate([faces, nonfaces], axis=0)
    y_test = np.array([1] * len(faces) + [0] * len(nonfaces))
    print(f"  [OK] Loaded {len(faces)} hold-out faces and {len(nonfaces)} hold-out non-faces.")

    # 4. Transform into Quantum Angles & Run Inference
    print(f"\n[4/4] Encoding to Quantum Angles & Running GPU Quantum Inference...")
    angles = encoder.transform(X_test)
    X_tensor = torch.tensor(angles, dtype=torch.float32, device=device)

    # Measure batch and per-sample latency
    latencies = []
    predictions = []
    probabilities = []

    batch_size = 32
    with torch.no_grad():
        for i in range(0, len(X_tensor), batch_size):
            xb = X_tensor[i:i+batch_size]
            t0 = time.perf_counter()
            logits = model(xb)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) / len(xb))

            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            predictions.extend(preds)
            probabilities.extend(probs)

    predictions = np.array(predictions)
    probabilities = np.array(probabilities)

    # Metrics
    tp = np.sum((predictions == 1) & (y_test == 1))
    fp = np.sum((predictions == 1) & (y_test == 0))
    tn = np.sum((predictions == 0) & (y_test == 0))
    fn = np.sum((predictions == 0) & (y_test == 1))

    accuracy = (tp + tn) / len(y_test) * 100
    precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    avg_latency_ms = np.mean(latencies) * 1000

    print("\n" + "=" * 65)
    print("                     EVALUATION RESULTS")
    print("=" * 65)
    print(f"  Accuracy:         {accuracy:.2f}% ({tp+tn}/{len(y_test)} correct)")
    print(f"  Precision:        {precision:.2f}%")
    print(f"  Recall:           {recall:.2f}%")
    print(f"  F1-Score:         {f1:.2f}%")
    print(f"  Avg Latency:      {avg_latency_ms:.2f} ms per sample on RTX 3050")
    print("\n  Confusion Matrix:")
    print(f"                 Pred Non-Face    Pred Face")
    print(f"   Actual Non-Face:   {tn:5d}         {fp:5d}")
    print(f"   Actual Face:       {fn:5d}         {tp:5d}")

    # Display 10 Sample Predictions
    print("\n" + "-" * 65)
    print(f" {'Sample':<8} | {'Ground Truth':<14} | {'Predicted':<12} | {'Confidence':<10} | {'Status':<6}")
    print("-" * 65)
    sample_indices = np.concatenate([
        np.random.choice(range(len(faces)), 5, replace=False),
        np.random.choice(range(len(faces), len(y_test)), 5, replace=False)
    ])
    for idx in sample_indices:
        gt = "Face (1)" if y_test[idx] == 1 else "Non-Face (0)"
        pred_label = "Face (1)" if predictions[idx] == 1 else "Non-Face (0)"
        conf = probabilities[idx][predictions[idx]] * 100
        match = "PASS" if predictions[idx] == y_test[idx] else "FAIL"
        print(f" #{idx:<7} | {gt:<14} | {pred_label:<12} | {conf:>7.2f}%   | [{match}]")
    print("-" * 65)

    return accuracy, avg_latency_ms


if __name__ == "__main__":
    evaluate_model()
