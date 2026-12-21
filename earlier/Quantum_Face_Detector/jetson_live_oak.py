"""Run the trained multi-person quantum face detector on Jetson CUDA and OAK."""

import argparse
import os
import time
from pathlib import Path

import cv2
import depthai as dai
import numpy as np
import torch
import tkinter as tk
from tkinter import messagebox, simpledialog
from PIL import Image, ImageTk

from quantum_live_detector.jetson_vqc_cuda import load_trained_vqc
from quantum_live_detector.preprocessing import ImageEnhancer, QuantumEncoder
from quantum_live_detector.secure_identity import EncryptedIdentityStore, normalize


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "quantum_live_detector" / "models"


def open_oak():
    pipeline = dai.Pipeline()
    camera = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    capability = dai.ImgFrameCapability()
    capability.size.fixed((640, 400))
    capability.fps.fixed(30)
    output = camera.requestOutput(capability, True)
    queue = output.createOutputQueue(maxSize=2, blocking=False)
    pipeline.start()
    return pipeline, queue


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=0, help="Stop after N processed frames")
    parser.add_argument("--output", type=Path, help="Write the latest annotated frame")
    parser.add_argument("--no-recognition", action="store_true")
    parser.add_argument("--recognition-threshold", type=float, default=0.45)
    parser.add_argument("--identity-database", type=Path, default=BASE_DIR / "private" / "identities.enc")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA PyTorch is required; run with the auv2024 environment")
    device = torch.device("cuda")
    print(f"[GPU] {torch.cuda.get_device_name(0)} | CUDA {torch.version.cuda}", flush=True)

    encoder = QuantumEncoder(n_components=8)
    if not encoder.load(str(MODEL_DIR / "pca_vqc_scratch.pkl"), str(MODEL_DIR / "scaler_vqc_scratch.pkl")):
        raise SystemExit("Could not load the trained PCA/scaler")
    model = load_trained_vqc(MODEL_DIR / "vqc_classifier_scratch.pth", device)
    with torch.inference_mode():
        probe = model(torch.zeros((1, 8), dtype=torch.float32, device=device))
    print(f"[CUDA self-test] VQC output device: {probe.device}", flush=True)
    enhancer = ImageEnhancer()
    detector = cv2.FaceDetectorYN.create(
        str(MODEL_DIR / "face_detection_yunet_2023mar.onnx"), "", (640, 400), 0.60, 0.30, 5000
    )
    recognizer = identity_store = None
    if not args.no_recognition:
        sface_path = MODEL_DIR / "face_recognition_sface_2021dec.onnx"
        if not sface_path.exists():
            raise SystemExit(f"SFace model missing: {sface_path}")
        recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
        identity_store = EncryptedIdentityStore(args.identity_database)
    print(f"[Ready] YuNet + CUDA VQC + SFace 128-D recognition ({len(identity_store.records) if identity_store else 0} identities)", flush=True)

    pipeline, queue = open_oak()
    processed = 0
    latest = None
    next_process = 0.0
    root = None
    preview_label = None
    ui_state = {"status": "H Help | R Register | L Identities | U Reload | Q Quit", "enrollment": None}
    if not args.headless:
        root = tk.Tk()
        root.title("Jetson Quantum Face Detector | CUDA")
        root.configure(bg="black")
        preview_label = tk.Label(root, bg="black")
        preview_label.pack(fill=tk.BOTH, expand=True)
        root.protocol("WM_DELETE_WINDOW", root.destroy)

        def show_help(_event=None):
            messagebox.showinfo(
                "Keyboard controls",
                "R  Register a consenting person\n"
                "L  List enrolled identities\n"
                "U  Reload the encrypted gallery\n"
                "H  Show this help\n"
                "Q / Esc  Quit\n\n"
                "Registration captures five samples. Keep exactly one face visible and slowly turn your head.",
                parent=root,
            )

        def begin_registration(_event=None):
            if identity_store is None:
                messagebox.showerror("Registration unavailable", "Recognition is disabled.", parent=root)
                return
            name = simpledialog.askstring("Register person", "Name (1-64 characters):", parent=root)
            if name is None:
                return
            try:
                name = identity_store.validate_name(name)
            except ValueError as error:
                messagebox.showerror("Invalid name", str(error), parent=root)
                return
            replace = False
            if name in identity_store.records:
                replace = messagebox.askyesno(
                    "Identity exists", f"Replace the existing enrollment for {name}?", parent=root
                )
                if not replace:
                    return
            ui_state["enrollment"] = {"name": name, "vectors": [], "last": 0.0, "replace": replace}
            ui_state["status"] = f"REGISTER {name}: look forward, then slowly turn left and right (0/5)"

        def list_identities(_event=None):
            names = sorted(identity_store.records) if identity_store is not None else []
            text = "\n".join(names) if names else "No identities enrolled."
            messagebox.showinfo("Enrolled identities", text, parent=root)

        def reload_gallery(_event=None):
            if identity_store is None:
                return
            try:
                refreshed = EncryptedIdentityStore(args.identity_database)
                identity_store.records = refreshed.records
                ui_state["status"] = f"Reloaded encrypted gallery: {len(identity_store.records)} identities"
            except Exception:
                messagebox.showerror("Reload failed", "The encrypted gallery could not be loaded.", parent=root)

        root.bind("<KeyPress-r>", begin_registration)
        root.bind("<KeyPress-R>", begin_registration)
        root.bind("<KeyPress-l>", list_identities)
        root.bind("<KeyPress-L>", list_identities)
        root.bind("<KeyPress-u>", reload_gallery)
        root.bind("<KeyPress-U>", reload_gallery)
        root.bind("<KeyPress-h>", show_help)
        root.bind("<KeyPress-H>", show_help)
        root.bind("<KeyPress-q>", lambda _event: root.destroy())
        root.bind("<KeyPress-Q>", lambda _event: root.destroy())
        root.bind("<Escape>", lambda _event: root.destroy())
        root.focus_force()
    try:
        while pipeline.isRunning():
            packet = queue.tryGet()
            if packet is None:
                time.sleep(0.005)
                continue
            now = time.monotonic()
            if now < next_process:
                continue
            next_process = now + 0.10
            frame = packet.getCvFrame()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detector.setInputSize((frame.shape[1], frame.shape[0]))
            _, faces = detector.detect(frame)
            if faces is not None:
                for face in faces:
                    x, y, width, height = face[:4]
                    detector_prob = float(face[-1])
                    x1, y1, x2, y2 = x, y, x + width, y + height
                    width, height = x2 - x1, y2 - y1
                    cx, crop_size = (x1 + x2) / 2, int(min(width, height) * 0.75)
                    vectors = []
                    for cy in (y1 + height * 0.35, y1 + height * 0.50, y1 + height * 0.65):
                        xa, ya = max(0, int(cx - crop_size / 2)), max(0, int(cy - crop_size / 2))
                        xb, yb = min(frame.shape[1], int(cx + crop_size / 2)), min(frame.shape[0], int(cy + crop_size / 2))
                        crop = rgb[ya:yb, xa:xb]
                        enhanced = enhancer.enhance(crop)
                        resized = cv2.resize(enhanced, (16, 16), interpolation=cv2.INTER_LINEAR)
                        vectors.append(resized.reshape(-1).astype(np.float32) / 255.0)
                    angles = encoder.transform(np.asarray(vectors))
                    tensor = torch.as_tensor(angles, dtype=torch.float32, device=device)
                    with torch.inference_mode():
                        scores = torch.softmax(model(tensor), dim=1)[:, 1]
                    quantum_score = float(scores.max().item() * 100)
                    confidence = max(quantum_score, float(detector_prob * 100))
                    color = (0, 255, 120) if quantum_score >= 15 or detector_prob >= 0.70 else (0, 0, 255)
                    identity, similarity = "FACE", 0.0
                    if identity_store is not None and color == (0, 255, 120):
                        aligned = recognizer.alignCrop(frame, face)
                        identity_vector = normalize(recognizer.feature(aligned).reshape(-1))
                        identity, similarity = identity_store.search(identity_vector, args.recognition_threshold)
                        enrollment = ui_state["enrollment"]
                        if enrollment is not None and len(faces) == 1 and now - enrollment["last"] >= 0.6:
                            enrollment["vectors"].append(identity_vector.copy())
                            enrollment["last"] = now
                            count = len(enrollment["vectors"])
                            ui_state["status"] = f"REGISTER {enrollment['name']}: slowly turn your head ({count}/5)"
                            if count >= 5:
                                master = normalize(np.mean(enrollment["vectors"], axis=0))
                                identity_store.enroll(
                                    enrollment["name"], [master] + enrollment["vectors"], replace=enrollment["replace"]
                                )
                                completed_name = enrollment["name"]
                                ui_state["enrollment"] = None
                                ui_state["status"] = f"REGISTERED {completed_name} securely | R Register another | Q Quit"
                                messagebox.showinfo(
                                    "Registration complete",
                                    f"{completed_name} was enrolled with five samples. Raw camera frames were not stored.",
                                    parent=root,
                                )
                    p1, p2 = (max(0, int(x1)), max(0, int(y1))), (min(frame.shape[1], int(x2)), min(frame.shape[0], int(y2)))
                    cv2.rectangle(frame, p1, p2, color, 2)
                    identity_text = f"{identity} {similarity:.2f}" if identity_store is not None else identity
                    cv2.putText(frame, f"{identity_text} | Q {quantum_score:.0f}% | CUDA", (p1[0], max(18, p1[1] - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
            cv2.rectangle(frame, (0, frame.shape[0] - 27), (frame.shape[1], frame.shape[0]), (15, 15, 15), -1)
            cv2.putText(frame, ui_state["status"], (7, frame.shape[0] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 240, 240), 1, cv2.LINE_AA)
            latest = frame
            processed += 1
            if processed % 30 == 0:
                print(f"[Running] {processed} frames | GPU memory {torch.cuda.memory_allocated() / 1048576:.1f} MiB", flush=True)
            if not args.headless:
                try:
                    preview_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    photo = ImageTk.PhotoImage(Image.fromarray(preview_rgb))
                    preview_label.configure(image=photo)
                    preview_label.image = photo
                    root.update_idletasks()
                    root.update()
                except tk.TclError:
                    break
            if args.frames and processed >= args.frames:
                break
    finally:
        if args.output and latest is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.output), latest)
        if root is not None:
            try:
                root.destroy()
            except tk.TclError:
                pass


if __name__ == "__main__":
    main()
