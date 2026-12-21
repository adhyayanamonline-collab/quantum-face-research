"""Run both CHAA recognition pipelines against live frames from an OAK RGB camera."""
import argparse
import importlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import cv2
import depthai as dai
import numpy as np
import torch
import tkinter as tk
from PIL import Image, ImageTk

ROOT = os.path.dirname(os.path.abspath(__file__))
WIDTH, HEIGHT, CAMERA_FPS = 640, 400, 30


def clear_app_modules():
    for name in list(sys.modules):
        if name == "app" or name.startswith("app."):
            del sys.modules[name]


def init_app(app_name):
    app_root = os.path.join(ROOT, app_name)
    sys.path.insert(0, app_root)
    cfgmod = importlib.import_module("app.config")
    gate_module = importlib.import_module("app.gate")
    embed_module = importlib.import_module("app.embedder")
    db_module = importlib.import_module("app.database")
    cfg = cfgmod.load_config()
    if app_name == "classical_face_recognition":
        gate = gate_module.ClassicalFaceGate(cfg)
        embedder = embed_module.ClassicalFaceEmbedder(cfg)
    else:
        gate = gate_module.FaceGate(cfg)
        embedder = embed_module.CustomFaceEmbedder(cfg)
    database = db_module.FaceDatabase(cfg)
    return gate, embedder, database, float(cfg.get("recognition", {}).get("recognition_threshold", 0.85))


def make_pipeline():
    if int(dai.__version__.split('.')[0]) >= 3:
        pipeline = dai.Pipeline()
        camera = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        capability = dai.ImgFrameCapability()
        capability.size.fixed((WIDTH, HEIGHT))
        capability.fps.fixed(CAMERA_FPS)
        output = camera.requestOutput(capability, True)
        return pipeline, output.createOutputQueue(maxSize=2, blocking=False)
    pipeline = dai.Pipeline()
    camera = pipeline.create(dai.node.ColorCamera)
    camera.setBoardSocket(dai.CameraBoardSocket.RGB)
    camera.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    camera.setPreviewSize(WIDTH, HEIGHT)
    camera.setInterleaved(False)
    camera.setFps(CAMERA_FPS)
    out = pipeline.create(dai.node.XLinkOut)
    out.setStreamName("rgb")
    camera.preview.link(out.input)
    return pipeline


def run_app(app_name, queue, max_frames, device_info, show=False):
    clear_app_modules()
    gate, embedder, database, threshold = init_app(app_name)
    out_path = os.path.join(ROOT, app_name, "results", "jetson_oak_live_test.mp4")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (WIDTH, HEIGHT))
    processed = candidate_count = accepted = vqc_positive = 0
    per_frame_ms = []
    start = time.perf_counter()
    root = None
    preview = None
    photo = None
    keep_running = {"value": True}
    if show:
        root = tk.Tk()
        root.title(f"CHAA OAK Live — {app_name}")
        preview = tk.Label(root)
        preview.pack()
        root.protocol("WM_DELETE_WINDOW", lambda: keep_running.update(value=False))
        root.bind("<Escape>", lambda _event: keep_running.update(value=False))
        root.bind("q", lambda _event: keep_running.update(value=False))
        root.update()

    while keep_running["value"] and (max_frames <= 0 or processed < max_frames):
        packet = queue.get()
        frame = packet.getCvFrame()
        if frame is None:
            continue
        tick = time.perf_counter()
        enhanced, boxes = gate.detect_candidates(frame)
        candidate_count += len(boxes)
        for box in boxes:
            x, y, w, h = box
            is_face, cnn_prob, aux_prob = gate.verify_face(enhanced, box)
            if app_name == "face_recognition_app" and aux_prob is not None and aux_prob >= 0.5:
                vqc_positive += 1
            if not is_face:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                continue
            accepted += 1
            emb = embedder.extract_embedding(frame, box)
            name, score = database.match(emb, threshold=threshold)
            color = (0, 210, 0) if name != "Unknown" else (0, 180, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{name} {score:.2f}", (x, max(22, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        elapsed_ms = (time.perf_counter() - tick) * 1000.0
        per_frame_ms.append(elapsed_ms)
        processed += 1
        cv2.putText(frame, f"{app_name} | {processed}/{max_frames} | {elapsed_ms:.0f} ms",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        writer.write(frame)
        if show:
            photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            preview.configure(image=photo)
            preview.image = photo
            root.update_idletasks()
            root.update()

    writer.release()
    if show:
        root.destroy()
    elapsed = time.perf_counter() - start
    return {
        "frames": processed,
        "candidate_boxes": candidate_count,
        "cnn_accepted_boxes": accepted,
        "vqc_positive_scores": vqc_positive if app_name == "face_recognition_app" else None,
        "database_enrolled_identities": database.count(),
        "mean_processing_ms_per_frame": float(np.mean(per_frame_ms)),
        "median_processing_ms_per_frame": float(np.median(per_frame_ms)),
        "live_pipeline_fps": float(processed / elapsed),
        "elapsed_seconds": elapsed,
        "video": out_path,
        "depthai_device": device_info,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=3,
                        help="Live frames per app; use 0 to run until q is pressed (default: 3)")
    parser.add_argument("--show", action="store_true", help="Show the processed live view on the Jetson desktop")
    parser.add_argument("--apps", nargs="+", default=["classical_face_recognition", "face_recognition_app"],
                        choices=["classical_face_recognition", "face_recognition_app"])
    args = parser.parse_args()

    available = dai.Device.getAllAvailableDevices()
    if not available:
        raise SystemExit("No DepthAI camera is available over USB.")
    info = available[0]
    info_text = {"mxid": info.getMxId() if hasattr(info, 'getMxId') else str(info.deviceId),
                 "name": str(info.name), "state": str(info.state)}
    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": "Jetson Xavier NX + OAK RGB camera",
        "camera_resolution": f"{WIDTH}x{HEIGHT}",
        "camera_nominal_fps": CAMERA_FPS,
        "execution_device": "cuda" if torch.cuda.is_available() else "cpu",
        "apps": {},
    }
    is_v3 = int(dai.__version__.split('.')[0]) >= 3
    if is_v3:
        pipeline, live_queue = make_pipeline()
    else:
        pipeline = make_pipeline()
    with (pipeline if is_v3 else dai.Device(pipeline, info)) as device:
        if is_v3:
            pipeline.start()
        queue = live_queue if is_v3 else device.getOutputQueue("rgb", maxSize=2, blocking=True)
        # Discard the first exposure/auto-white-balance frames.
        for _ in range(5):
            queue.get()
        for app_name in args.apps:
            print(f"Running {app_name} on {args.frames} live OAK frames...", flush=True)
            results["apps"][app_name] = run_app(app_name, queue, args.frames, info_text, args.show)
            print(json.dumps(results["apps"][app_name], indent=2), flush=True)
    out_json = os.path.join(ROOT, "JETSON_OAK_LIVE_TEST.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
