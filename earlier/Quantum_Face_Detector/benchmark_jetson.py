"""Benchmark current Jetson VQC training compute and complete live inference stages."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import cv2
import depthai as dai
import numpy as np
import torch

from quantum_live_detector.jetson_vqc_cuda import JetsonCudaVQC, load_trained_vqc
from quantum_live_detector.preprocessing import ImageEnhancer, QuantumEncoder
from quantum_live_detector.secure_identity import EncryptedIdentityStore, normalize


BASE = Path(__file__).resolve().parent
MODELS = BASE / "quantum_live_detector" / "models"


def stats(values):
    ordered = sorted(values)
    if not ordered:
        return None
    return {
        "count": len(ordered),
        "mean_ms": statistics.mean(ordered),
        "median_ms": statistics.median(ordered),
        "p95_ms": ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)],
        "max_ms": ordered[-1],
    }


def timed_cuda(call):
    torch.cuda.synchronize()
    start = time.perf_counter()
    value = call()
    torch.cuda.synchronize()
    return value, (time.perf_counter() - start) * 1000


def benchmark_training(device, batch_size=64, steps=30):
    model = JetsonCudaVQC().to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.CrossEntropyLoss()
    x = torch.rand(batch_size, 8, device=device) * np.pi
    y = torch.randint(0, 2, (batch_size,), device=device)

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        return float(loss.detach())

    for _ in range(5):
        step()
    train_ms = [timed_cuda(step)[1] for _ in range(steps)]
    model.eval()
    with torch.inference_mode():
        for _ in range(5):
            model(x)
        validation_ms = [timed_cuda(lambda: model(x))[1] for _ in range(steps)]
    train_batches = math.ceil(20000 / batch_size)
    validation_batches = math.ceil(5000 / batch_size)
    seconds_per_epoch = (statistics.mean(train_ms) * train_batches + statistics.mean(validation_ms) * validation_batches) / 1000
    return {
        "contract": {"total_samples": 25000, "train_samples": 20000, "validation_samples": 5000,
                     "epochs": 30, "batch_size": batch_size, "train_batches_per_epoch": train_batches,
                     "validation_batches_per_epoch": validation_batches},
        "train_batch": stats(train_ms),
        "validation_batch": stats(validation_ms),
        "estimated_model_compute_seconds_per_epoch": seconds_per_epoch,
        "estimated_model_compute_seconds_30_epochs": seconds_per_epoch * 30,
        "excludes": ["archive I/O", "image decoding", "CLAHE/gamma preprocessing", "PCA fitting", "plotting"],
    }


def open_oak():
    pipeline = dai.Pipeline()
    camera = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    capability = dai.ImgFrameCapability(); capability.size.fixed((640, 400)); capability.fps.fixed(30)
    queue = camera.requestOutput(capability, True).createOutputQueue(maxSize=2, blocking=False)
    pipeline.start()
    return pipeline, queue


def benchmark_inference(device, frame_count=120, image_path=None):
    detector = cv2.FaceDetectorYN.create(str(MODELS / "face_detection_yunet_2023mar.onnx"), "", (640, 400), 0.60, 0.30, 5000)
    recognizer = cv2.FaceRecognizerSF.create(str(MODELS / "face_recognition_sface_2021dec.onnx"), "")
    encoder = QuantumEncoder(n_components=8); encoder.load(str(MODELS / "pca_vqc_scratch.pkl"), str(MODELS / "scaler_vqc_scratch.pkl"))
    model = load_trained_vqc(MODELS / "vqc_classifier_scratch.pth", device)
    enhancer = ImageEnhancer()
    store = EncryptedIdentityStore(BASE / "private" / "identities.enc")
    pipeline = queue = None
    fixed_frame = cv2.imread(str(image_path)) if image_path else None
    if image_path and fixed_frame is None:
        raise ValueError(f"Cannot read benchmark image: {image_path}")
    if fixed_frame is None:
        pipeline, queue = open_oak()
    measurements = {name: [] for name in ("detect", "preprocess", "vqc", "sface_search", "complete")}
    faces_seen = 0
    try:
        for _ in range(frame_count):
            frame = fixed_frame.copy() if fixed_frame is not None else queue.get().getCvFrame()
            total_start = time.perf_counter()
            start = time.perf_counter(); detector.setInputSize((frame.shape[1], frame.shape[0])); _, faces = detector.detect(frame)
            measurements["detect"].append((time.perf_counter() - start) * 1000)
            if faces is not None and len(faces):
                face = max(faces, key=lambda row: row[2] * row[3]); faces_seen += 1
                x, y, w, h = face[:4]; cx = x + w / 2; size = int(min(w, h) * 0.75)
                start = time.perf_counter(); vectors = []
                for cy in (y + h * 0.35, y + h * 0.50, y + h * 0.65):
                    xa, ya = max(0, int(cx-size/2)), max(0, int(cy-size/2)); xb, yb = min(frame.shape[1], int(cx+size/2)), min(frame.shape[0], int(cy+size/2))
                    crop = cv2.cvtColor(frame[ya:yb, xa:xb], cv2.COLOR_BGR2RGB)
                    vectors.append(cv2.resize(enhancer.enhance(crop), (16, 16)).reshape(-1).astype(np.float32)/255)
                angles = encoder.transform(np.asarray(vectors)); measurements["preprocess"].append((time.perf_counter()-start)*1000)
                tensor = torch.as_tensor(angles, dtype=torch.float32, device=device)
                _, elapsed = timed_cuda(lambda: torch.softmax(model(tensor), dim=1)); measurements["vqc"].append(elapsed)
                start = time.perf_counter(); aligned = recognizer.alignCrop(frame, face); emb = normalize(recognizer.feature(aligned).reshape(-1)); store.search(emb, .45)
                measurements["sface_search"].append((time.perf_counter()-start)*1000)
            measurements["complete"].append((time.perf_counter()-total_start)*1000)
    finally:
        pass
    return {"source": "fixed-image" if fixed_frame is not None else "oak-camera", "frames": frame_count, "frames_with_face": faces_seen, "stages": {k: stats(v) for k, v in measurements.items()},
            "effective_fps_from_mean_complete": 1000/statistics.mean(measurements["complete"])}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--frames", type=int, default=120); parser.add_argument("--image", type=Path); parser.add_argument("--output", type=Path, default=BASE/"jetson_benchmark.json")
    args = parser.parse_args()
    if not torch.cuda.is_available(): raise SystemExit("CUDA is required")
    device = torch.device("cuda")
    result = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
              "training_compute": benchmark_training(device), "live_inference": benchmark_inference(device, args.frames, args.image)}
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8"); print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
