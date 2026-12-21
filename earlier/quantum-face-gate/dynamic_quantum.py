"""Continuous quantum face detection with fixed windows; no learned classical detector."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from threading import Event, Lock, Thread
import time

import cv2
import numpy as np
import torch

from quantum_gate import load_gate

TITLE = "Quantum Face Detection | Experimental | No Registration"


def windows(width, height):
    boxes = []
    sizes = sorted({max(16, int(min(width, height)*ratio)) for ratio in (0.12, 0.20, 0.32, 0.52, 0.85, 1.0)})
    for size in sizes:
        if size > min(width, height):
            continue
        step = max(1, int(size*0.75))
        xs = sorted(set(range(0, width-size+1, step)) | {width-size, (width-size)//2})
        ys = sorted(set(range(0, height-size+1, step)) | {height-size, (height-size)//2})
        boxes.extend((x, y, size, size) for y in ys for x in xs)
    return boxes


def suppress(boxes, probabilities, threshold):
    selected = []
    for index in np.argsort(probabilities)[::-1]:
        score = float(probabilities[index])
        if score < threshold:
            break
        box = boxes[index]
        x, y, w, h = box
        duplicate = False
        for previous, _ in selected:
            px, py, pw, ph = previous
            intersection = max(0, min(x+w, px+pw)-max(x, px))*max(0, min(y+h, py+ph)-max(y, py))
            if intersection / (w*h+pw*ph-intersection) > 0.25:
                duplicate = True
                break
        if not duplicate:
            selected.append((box, score))
    return selected


def scan(frame, gate, threshold, batch_size=32):
    started = time.monotonic()
    boxes = windows(frame.shape[1], frame.shape[0])
    crops = [frame[y:y+h, x:x+w] for x, y, w, h in boxes]
    scores = gate.probabilities(crops, batch_size)
    selected = suppress(boxes, scores, threshold)
    result = {"timestamp": time.time(), "face_detected": bool(selected),
              "quantum_device": str(getattr(gate, "device", "cpu")),
              "window_count": len(boxes), "maximum_score": float(scores.max()) if len(scores) else 0,
              "threshold": threshold, "processing_ms": (time.monotonic()-started)*1000,
              "faces": [{"box": list(box), "score": score} for box, score in selected]}
    annotated = frame.copy()
    for box, score in selected:
        x, y, w, h = box
        cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 220, 0), 2)
        cv2.putText(annotated, f"Face Q={score:.3f}", (x, max(18, y-5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 220, 0), 1, cv2.LINE_AA)
    return annotated, result


class Camera:
    def __init__(self, source):
        self.source = source
        self.stop = Event()
        self.lock = Lock()
        self.latest = None
        self.sequence = 0
        self.error = None
        self.thread = Thread(target=self.receive, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=5)

    def publish(self, frame):
        with self.lock:
            self.latest = frame
            self.sequence += 1

    def receive(self):
        try:
            if self.source == "oak":
                import depthai as dai
                with dai.Pipeline(dai.Device()) as pipeline:
                    camera = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
                    capability = dai.ImgFrameCapability()
                    capability.size.fixed((640, 400))
                    capability.fps.fixed(30)
                    output = camera.requestOutput(capability, True)
                    queue = output.createOutputQueue(maxSize=2, blocking=False)
                    pipeline.start()
                    while not self.stop.is_set() and pipeline.isRunning():
                        packet = queue.tryGet()
                        if packet is not None:
                            self.publish(packet.getCvFrame())
                        else:
                            self.stop.wait(0.01)
            else:
                capture = cv2.VideoCapture(self.source)
                try:
                    if not capture.isOpened():
                        raise RuntimeError("Cannot open camera")
                    while not self.stop.is_set():
                        ok, frame = capture.read()
                        if not ok:
                            raise RuntimeError("Camera stream ended")
                        self.publish(frame)
                finally:
                    capture.release()
        except Exception as error:
            self.error = str(error)


def show(frame, result, age=0):
    image = frame.copy()
    cv2.rectangle(image, (0, 0), (image.shape[1], 63), (20, 20, 20), -1)
    if result is None:
        lines = ["Quantum face detector: analyzing...", "Continuous scanning | Q quit | CPU quantum simulator"]
    else:
        label = "Face detected" if result["face_detected"] else "No face detected"
        lines = [f"{label} | {result['window_count']} quantum windows | Q quit",
                 f"Scan: {result['processing_ms']:.0f} ms | result age {age:.1f}s | no registration"]
    for y, text in zip((23, 49), lines):
        cv2.putText(image, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.imshow(TITLE, image)
    key = cv2.waitKey(20) & 0xff
    visible = cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE)
    return key in (27, ord("q")) or visible == 0 or (visible < 0 and os.name == "nt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--oak", action="store_true")
    source.add_argument("--camera", type=int)
    source.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path, help="New annotated output for --image")
    parser.add_argument("--threshold", type=float, help="Default: bundle's calibration threshold")
    parser.add_argument("--allow-linear-head", action="store_true",
                        help="Try the pilot VQC with its classical output layer")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--frames", type=int, default=0, help="Stop after N analyzed camera frames; 0 means continuous")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--events", type=Path, help="New JSONL log of completed scans")
    args = parser.parse_args()
    if args.batch_size < 1 or args.frames < 0 or (args.output and not args.image):
        parser.error("Invalid batch size, frame count or output option")
    if args.output and args.output.exists():
        parser.error("Output already exists")
    log = None
    try:
        torch.set_num_threads(2)
        cv2.setNumThreads(2)
        gate = load_gate(args.bundle, args.device)
        architectures = {"vqc8x3-z1-measurement-v1", "torch-vqc8-reupload-z1-v2", "torch-vqc8-local-zmean-v3"}
        if args.allow_linear_head:
            architectures.add("vqc8x3-z2-linear2-v1")
        if gate.metadata["architecture"] not in architectures:
            raise ValueError("This scanner requires the measurement-head model; train with --measurement-head")
        threshold = gate.metadata["threshold"] if args.threshold is None else args.threshold
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Threshold must be in [0,1]")
        if args.events:
            args.events.parent.mkdir(parents=True, exist_ok=True)
            log = args.events.open("x", encoding="utf-8")
        def record(result):
            line = json.dumps(result)
            print(line, flush=True)
            if log:
                log.write(line+"\n")
                log.flush()
        print(json.dumps({"mode": "continuous quantum face detection", "architecture": gate.metadata["architecture"],
                          "simulator": gate.metadata.get("simulator", "default.qubit CPU"),
                          "quantum_device": str(getattr(gate, "device", "cpu")), "threshold": threshold,
                          "learned_classical_detector": False, "registration": False}), flush=True)
        if args.image:
            frame = cv2.imread(str(args.image))
            if frame is None:
                raise ValueError("Cannot read image")
            annotated, result = scan(frame, gate, threshold, args.batch_size)
            record(result)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(args.output), annotated):
                    raise ValueError("Cannot save output image")
            return
        future, previous, count = None, 0, 0
        annotated, result, completed = None, None, time.monotonic()
        with Camera("oak" if args.oak else args.camera) as camera, ThreadPoolExecutor(max_workers=1) as executor:
            while True:
                if camera.error:
                    raise RuntimeError(camera.error)
                if future is not None and future.done():
                    annotated, result = future.result()
                    completed = time.monotonic()
                    record(result)
                    count += 1
                    future = None
                    if args.frames and count >= args.frames:
                        break
                with camera.lock:
                    latest, sequence = camera.latest, camera.sequence
                if latest is not None and sequence != previous and future is None:
                    previous = sequence
                    future = executor.submit(scan, latest.copy(), gate, threshold, args.batch_size)
                if not args.headless:
                    preview = annotated if annotated is not None else latest if latest is not None else np.zeros((400, 640, 3), np.uint8)
                    if show(preview, result, time.monotonic()-completed):
                        break
                else:
                    camera.stop.wait(0.02)
    except (ValueError, OSError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    finally:
        if log:
            log.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
