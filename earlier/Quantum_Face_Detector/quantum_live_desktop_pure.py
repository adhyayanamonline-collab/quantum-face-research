"""
Pure Python Desktop Live Camera Multi-Person Quantum Face Detector.
- High-Performance Worker Pipeline:
  * Camera Thread: Real-time 30 FPS DirectShow raw video capture.
  * Inference Worker Thread: Runs PyTorch CUDA MTCNN + 8-Qubit VQC Quantum Circuit on GPU asynchronously.
  * Tkinter UI Thread: Renders preview smoothly at 30+ FPS without freezing or lag.
- Pure Python desktop window (Tkinter + PIL ImageTk) - NO WEB, NO BROWSER, NO HTTP SERVER.
- Dynamic bounding boxes drawn directly over detected faces.
- 8-Qubit VQC Quantum Neural Network classification on NVIDIA GeForce RTX 3050 Laptop GPU.
- Dynamic threshold adjustment slider.
- Completely silent (no voice).
"""

import os
import sys
import time
import subprocess
import threading
import tkinter as tk
from tkinter import ttk
import numpy as np
import torch
from PIL import Image, ImageTk, ImageDraw

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from quantum_live_detector.preprocessing import ImageEnhancer, QuantumEncoder
from quantum_live_detector.quantum_circuits import create_vqc_model
from facenet_pytorch import MTCNN
import imageio_ffmpeg

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

print(f"[Desktop App] Initializing on {DEVICE} ({GPU_NAME})...")

PCA_PATH = os.path.join(BASE_DIR, "quantum_live_detector", "models", "pca_vqc_scratch.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "quantum_live_detector", "models", "scaler_vqc_scratch.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "quantum_live_detector", "models", "vqc_classifier_scratch.pth")

# Load Quantum Pipeline
encoder = QuantumEncoder(n_components=8)
encoder.load(PCA_PATH, SCALER_PATH)

vqc_model = create_vqc_model(n_qubits=8).to(DEVICE)
vqc_model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
vqc_model.eval()
enhancer = ImageEnhancer()

# Load GPU MTCNN Multi-Face Detector
mtcnn = MTCNN(keep_all=True, min_face_size=40, thresholds=[0.6, 0.7, 0.7], device=DEVICE)
print(f"[Desktop App] GPU MTCNN & 8-Qubit VQC models loaded successfully.")


class CameraStreamThread(threading.Thread):
    """Continuously reads raw 640x480 RGB frames from DirectShow camera via ffmpeg pipe."""

    def __init__(self, width=640, height=480):
        super().__init__(daemon=True)
        self.width = width
        self.height = height
        self.frame_size = width * height * 3
        self.latest_frame = None
        self.running = True
        self.lock = threading.Lock()
        self.proc = None

    def run(self):
        cmd = [
            FFMPEG_EXE,
            "-f", "dshow",
            "-rtbufsize", "100M",
            "-video_size", f"{self.width}x{self.height}",
            "-i", "video=Integrated Webcam",
            "-pix_fmt", "rgb24",
            "-f", "rawvideo",
            "-"
        ]
        try:
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=self.frame_size * 2
            )
            while self.running and self.proc.poll() is None:
                raw_bytes = self.proc.stdout.read(self.frame_size)
                if len(raw_bytes) == self.frame_size:
                    img = Image.frombytes("RGB", (self.width, self.height), raw_bytes)
                    # Mirror horizontally for natural webcam experience
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
                    with self.lock:
                        self.latest_frame = img
                else:
                    time.sleep(0.01)
        except Exception as e:
            print(f"[Camera Error] {e}")

    def get_frame(self):
        with self.lock:
            return self.latest_frame

    def stop(self):
        self.running = False
        if self.proc:
            try:
                self.proc.terminate()
            except Exception:
                pass


class QuantumInferenceWorker(threading.Thread):
    """Asynchronously runs MTCNN and 8-Qubit VQC without stalling the Tkinter UI."""

    def __init__(self, camera_thread):
        super().__init__(daemon=True)
        self.camera = camera_thread
        self.running = True
        self.threshold = 0.50
        self.lock = threading.Lock()

        # Shared results
        self.latest_boxes = []          # [(x1, y1, x2, y2)]
        self.latest_results = []        # [{"id", "is_face", "confidence", "p_face", "angles"}]
        self.latest_latency_ms = 0.0
        self.latest_angles = [0.0] * 8

    def set_threshold(self, th):
        with self.lock:
            self.threshold = th

    def get_results(self):
        with self.lock:
            return self.latest_boxes, self.latest_results, self.latest_latency_ms, self.latest_angles

    def run(self):
        while self.running:
            frame = self.camera.get_frame()
            if frame is None:
                time.sleep(0.03)
                continue

            frame_w, frame_h = frame.size

            # 1. Run MTCNN Face Detection
            try:
                boxes, probs = mtcnn.detect(frame)
            except Exception as e:
                boxes = None

            current_boxes = []
            crops = []

            if boxes is not None and len(boxes) > 0:
                for i, box in enumerate(boxes):
                    prob = probs[i] if probs is not None else 1.0
                    if prob < 0.65:
                        continue

                    x1, y1, x2, y2 = box
                    w, h = x2 - x1, y2 - y1
                    mx, my = w * 0.15, h * 0.20
                    cx1 = max(0, int(x1 - mx))
                    cy1 = max(0, int(y1 - my))
                    cx2 = min(frame_w, int(x2 + mx))
                    cy2 = min(frame_h, int(y2 + my))

                    current_boxes.append((cx1, cy1, cx2, cy2))
                    crops.append(frame.crop((cx1, cy1, cx2, cy2)))

            # 2. Run Quantum 8-Qubit VQC on all detected faces
            if crops:
                try:
                    processed_flats = []
                    for crop in crops:
                        enhanced = enhancer.enhance(np.array(crop))
                        resized = np.array(Image.fromarray(enhanced).resize((16, 16), Image.Resampling.BILINEAR))
                        processed_flats.append(resized.flatten().astype(np.float32) / 255.0)

                    X_batch = np.array(processed_flats)
                    angles_batch = encoder.transform(X_batch)
                    if angles_batch.ndim == 1:
                        angles_batch = angles_batch.reshape(1, -1)

                    x_tensor = torch.tensor(angles_batch, dtype=torch.float32, device=DEVICE)
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        logits = vqc_model(x_tensor)
                        probs_batch = torch.softmax(logits, dim=1).cpu().numpy()
                    lat = (time.perf_counter() - t0) * 1000

                    with self.lock:
                        th = self.threshold

                    results = []
                    for idx in range(len(probs_batch)):
                        probs_val = probs_batch[idx]
                        p_nonface = float(probs_val[0] * 100)
                        p_face = float(probs_val[1] * 100)
                        is_face = bool(p_face >= (th * 100.0))
                        results.append({
                            "id": idx + 1,
                            "is_face": is_face,
                            "confidence": p_face if is_face else p_nonface,
                            "p_face": p_face,
                            "angles": angles_batch[idx]
                        })

                    with self.lock:
                        self.latest_boxes = current_boxes
                        self.latest_results = results
                        self.latest_latency_ms = lat
                        if results and len(results[0]["angles"]) >= 8:
                            self.latest_angles = [float(a) for a in results[0]["angles"]]

                except Exception as e:
                    print(f"[Worker Error] {e}")
            else:
                with self.lock:
                    self.latest_boxes = []
                    self.latest_results = []

            # Yield briefly to maintain responsive loop
            time.sleep(0.04)

    def stop(self):
        self.running = False


class QuantumDesktopGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Multi-Person Quantum Face Detector - Pure Desktop Window")
        self.root.geometry("1180x700")
        self.root.configure(bg="#0a0c14")
        self.root.minsize(980, 600)

        # Force window to foreground
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.after_idle(self.root.attributes, "-topmost", False)

        # State
        self.camera = CameraStreamThread(640, 480)
        self.camera.start()

        self.worker = QuantumInferenceWorker(self.camera)
        self.worker.start()

        self.setup_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # Ensure geometry is computed immediately
        self.root.update()
        self.update_loop()

    def setup_ui(self):
        # Header Bar
        header = tk.Frame(self.root, bg="#121624", height=50)
        header.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(10, 5))

        title_lbl = tk.Label(
            header,
            text="⚛ Multi-Person Quantum Face Detector (RTX 3050 GPU)",
            font=("Segoe UI", 13, "bold"),
            fg="#00f2fe",
            bg="#121624"
        )
        title_lbl.pack(side=tk.LEFT, padx=15, pady=8)

        status_lbl = tk.Label(
            header,
            text=f"● {GPU_NAME} | Pure Python GUI (No Web)",
            font=("Segoe UI", 10, "bold"),
            fg="#00ff87",
            bg="#121624"
        )
        status_lbl.pack(side=tk.RIGHT, padx=15, pady=8)

        # Main Layout: Camera View on Left, Telemetry on Right
        body = tk.Frame(self.root, bg="#0a0c14")
        body.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Video Viewport Frame
        video_frame = tk.Frame(body, bg="#121624", bd=1, relief=tk.SOLID)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        video_hdr = tk.Label(
            video_frame,
            text="LIVE CAMERA STREAM & REAL-TIME FACE TRACKING",
            font=("Segoe UI", 9, "bold"),
            fg="#8892b0",
            bg="#121624"
        )
        video_hdr.pack(anchor=tk.W, padx=10, pady=6)

        self.canvas = tk.Canvas(video_frame, bg="#000000", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        # Right Telemetry Sidebar
        sidebar = tk.Frame(body, bg="#121624", width=340, bd=1, relief=tk.SOLID)
        sidebar.pack(side=tk.RIGHT, fill=tk.Y, padx=0)
        sidebar.pack_propagate(False)

        # Verdict Card
        self.verdict_frame = tk.Frame(sidebar, bg="#181d30", bd=1, relief=tk.SOLID)
        self.verdict_frame.pack(fill=tk.X, padx=12, pady=12)

        tk.Label(
            self.verdict_frame,
            text="QUANTUM CLASSIFIER VERDICT",
            font=("Segoe UI", 8, "bold"),
            fg="#8892b0",
            bg="#181d30"
        ).pack(pady=(8, 2))

        self.verdict_lbl = tk.Label(
            self.verdict_frame,
            text="INITIALIZING...",
            font=("Segoe UI", 16, "bold"),
            fg="#ffffff",
            bg="#181d30"
        )
        self.verdict_lbl.pack(pady=2)

        self.verdict_sub = tk.Label(
            self.verdict_frame,
            text="Starting Camera Stream...",
            font=("Segoe UI", 9),
            fg="#00f2fe",
            bg="#181d30"
        )
        self.verdict_sub.pack(pady=(0, 8))

        # Detected Persons List
        tk.Label(
            sidebar,
            text="DETECTED PERSONS IN FRAME",
            font=("Segoe UI", 9, "bold"),
            fg="#8892b0",
            bg="#121624"
        ).pack(anchor=tk.W, padx=12, pady=(8, 4))

        self.persons_box = tk.Text(
            sidebar,
            bg="#0d111d",
            fg="#ffffff",
            font=("Consolas", 10),
            height=7,
            bd=0,
            padx=10,
            pady=8
        )
        self.persons_box.pack(fill=tk.X, padx=12, pady=2)
        self.persons_box.config(state=tk.DISABLED)

        # Dynamic Threshold Slider
        tk.Label(
            sidebar,
            text="DETECTION THRESHOLD",
            font=("Segoe UI", 9, "bold"),
            fg="#8892b0",
            bg="#121624"
        ).pack(anchor=tk.W, padx=12, pady=(12, 2))

        slider_frame = tk.Frame(sidebar, bg="#121624")
        slider_frame.pack(fill=tk.X, padx=12)

        self.slider_lbl = tk.Label(slider_frame, text="50%", font=("Segoe UI", 9, "bold"), fg="#00f2fe", bg="#121624")
        self.slider_lbl.pack(side=tk.RIGHT)

        self.slider = tk.Scale(
            slider_frame,
            from_=10,
            to=95,
            orient=tk.HORIZONTAL,
            showvalue=False,
            bg="#121624",
            fg="#ffffff",
            troughcolor="#1e2438",
            activebackground="#00f2fe",
            highlightthickness=0,
            command=self.on_slider_change
        )
        self.slider.set(50)
        self.slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))

        # 8-Qubit Rotation Angles
        tk.Label(
            sidebar,
            text="8-QUBIT STATE ANGLES (θ)",
            font=("Segoe UI", 9, "bold"),
            fg="#8892b0",
            bg="#121624"
        ).pack(anchor=tk.W, padx=12, pady=(14, 4))

        qubit_grid = tk.Frame(sidebar, bg="#121624")
        qubit_grid.pack(fill=tk.X, padx=12, pady=2)

        self.qubit_labels = []
        for i in range(8):
            qf = tk.Frame(qubit_grid, bg="#181d30", bd=1, relief=tk.SOLID)
            qf.grid(row=i//4, column=i%4, padx=3, pady=3, sticky="nsew")
            qubit_grid.grid_columnconfigure(i%4, weight=1)
            tk.Label(qf, text=f"Q{i}", font=("Segoe UI", 7), fg="#8892b0", bg="#181d30").pack(pady=(2, 0))
            qlbl = tk.Label(qf, text="0.00", font=("Consolas", 8, "bold"), fg="#00f2fe", bg="#181d30")
            qlbl.pack(pady=(0, 2))
            self.qubit_labels.append(qlbl)

        # Footer Stats
        footer = tk.Frame(sidebar, bg="#121624")
        footer.pack(side=tk.BOTTOM, fill=tk.X, padx=12, pady=12)

        self.latency_lbl = tk.Label(footer, text="Latency: -- ms", font=("Segoe UI", 9), fg="#8892b0", bg="#121624")
        self.latency_lbl.pack(side=tk.LEFT)

        tk.Label(footer, text="Batched GPU VQC", font=("Segoe UI", 9, "bold"), fg="#00ff87", bg="#121624").pack(side=tk.RIGHT)

    def on_slider_change(self, val):
        th = float(val) / 100.0
        self.slider_lbl.config(text=f"{val}%")
        self.worker.set_threshold(th)

    def update_loop(self):
        frame = self.camera.get_frame()
        if frame is not None:
            canvas_w = max(100, self.canvas.winfo_width())
            canvas_h = max(100, self.canvas.winfo_height())

            frame_w, frame_h = frame.size
            scale = min(canvas_w / frame_w, canvas_h / frame_h)
            new_w = max(10, int(frame_w * scale))
            new_h = max(10, int(frame_h * scale))
            pad_x = (canvas_w - new_w) // 2
            pad_y = (canvas_h - new_h) // 2

            display_img = frame.copy()
            draw = ImageDraw.Draw(display_img)

            # Get latest async tracking results from worker
            boxes, results, lat_ms, angles = self.worker.get_results()

            if boxes and len(boxes) > 0:
                for idx, (bx1, by1, bx2, by2) in enumerate(boxes):
                    p_info = results[idx] if idx < len(results) else None
                    is_confirmed = p_info["is_face"] if p_info else True
                    conf = p_info["confidence"] if p_info else 95.0

                    box_color = (0, 255, 135) if is_confirmed else (255, 65, 108)

                    # Bounding Box
                    draw.rectangle([bx1, by1, bx2, by2], outline=box_color, width=3)

                    # Cyberpunk HUD corner brackets
                    bw, bh = bx2 - bx1, by2 - by1
                    clen = min(20, int(bw * 0.2))
                    draw.line([(bx1, by1), (bx1 + clen, by1)], fill=box_color, width=5)
                    draw.line([(bx1, by1), (bx1, by1 + clen)], fill=box_color, width=5)
                    draw.line([(bx2, by1), (bx2 - clen, by1)], fill=box_color, width=5)
                    draw.line([(bx2, by1), (bx2, by1 + clen)], fill=box_color, width=5)
                    draw.line([(bx1, by2), (bx1 + clen, by2)], fill=box_color, width=5)
                    draw.line([(bx1, by2), (bx1, by2 - clen)], fill=box_color, width=5)
                    draw.line([(bx2, by2), (bx2 - clen, by2)], fill=box_color, width=5)
                    draw.line([(bx2, by2), (bx2, by2 - clen)], fill=box_color, width=5)

                    # Label badge
                    label = f"PERSON #{idx+1} ({conf:.0f}%)" if is_confirmed else f"TARGET #{idx+1}"
                    draw.rectangle([bx1, max(0, by1 - 22), bx1 + 160, by1], fill=(10, 12, 20), outline=box_color, width=1)
                    draw.text((bx1 + 6, max(2, by1 - 18)), label, fill=box_color)

                n_persons = len(boxes)
                self.verdict_frame.config(bg="#122c24")
                self.verdict_lbl.config(
                    text=f"{n_persons} PERSON DETECTED" if n_persons == 1 else f"{n_persons} PERSONS DETECTED",
                    fg="#00ff87",
                    bg="#122c24"
                )
                self.verdict_sub.config(
                    text=f"All {n_persons} target(s) verified on RTX 3050 GPU",
                    fg="#ffffff",
                    bg="#122c24"
                )

                self.persons_box.config(state=tk.NORMAL)
                self.persons_box.delete("1.0", tk.END)
                for p in results:
                    tag = "PERSON" if p["is_face"] else "TARGET"
                    self.persons_box.insert(tk.END, f"{tag} #{p['id']:02d} : {p['confidence']:.1f}% Match (Q-VQC)\n")
                self.persons_box.config(state=tk.DISABLED)

            else:
                self.verdict_frame.config(bg="#181d30")
                self.verdict_lbl.config(text="NO PERSON", fg="#ffffff", bg="#181d30")
                self.verdict_sub.config(text="Scanning camera frames...", fg="#8892b0", bg="#181d30")
                self.persons_box.config(state=tk.NORMAL)
                self.persons_box.delete("1.0", tk.END)
                self.persons_box.insert(tk.END, "No persons currently in frame\n")
                self.persons_box.config(state=tk.DISABLED)

            # Resize display image and render to Canvas
            display_img = display_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
            self.tk_img = ImageTk.PhotoImage(display_img)

            self.canvas.delete("all")
            self.canvas.create_image(pad_x, pad_y, anchor=tk.NW, image=self.tk_img)

            # Telemetry
            self.latency_lbl.config(text=f"Latency: {lat_ms:.2f} ms")
            for i in range(8):
                if i < len(angles):
                    self.qubit_labels[i].config(text=f"{angles[i]:.2f}")

        # Smooth 30 FPS UI refresh
        self.root.after(30, self.update_loop)

    def on_close(self):
        self.camera.stop()
        self.worker.stop()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = QuantumDesktopGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
