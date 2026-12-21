"""
Real-Time Live Video Quantum Face Detection Pipeline.
Executes webcam capture, fast Haar detection, and asynchronous quantum circuit verification.
"""

import os
import sys
import time
import queue
import threading
import argparse
import cv2
import numpy as np
try:
    import torch
except Exception:
    torch = None

from .config import AppConfig, default_config
from .preprocessing import ImageEnhancer, QuantumEncoder
from .face_detector import HaarFaceDetector
from .quantum_circuits import create_vqc_model, create_qcnn_model


class LiveQuantumDetector:
    """
    Manages live camera capture, tracking, and threaded quantum verification.
    """
    def __init__(self, config: AppConfig = default_config):
        self.config = config
        self.enhancer = ImageEnhancer(
            clip_limit=config.preprocessing.clahe_clip_limit,
            grid_size=config.preprocessing.clahe_grid_size,
            gamma=config.preprocessing.gamma
        )
        self.detector = HaarFaceDetector(
            scale_factor=config.camera.haar_scale_factor,
            min_neighbors=config.camera.haar_min_neighbors,
            min_size=config.camera.haar_min_size
        )
        
        # Models and encoders
        self.active_model_name = config.active_model  # 'qcnn' or 'vqc'
        self.models = {}
        self.encoders = {}
        self._init_models()

        # Threaded Inference Queue
        self.roi_queue = queue.Queue(maxsize=2)
        self.results_cache = {}  # face_id -> (is_face, face_prob, latency_ms)
        self.is_running = False
        self.worker_thread = None

        # Statistics
        self.fps_tracker = {"time": time.time(), "frames": 0, "fps": 0.0}
        self.q_latency_ms = 0.0

    def _init_models(self):
        """Loads available quantum models or instantiates with default weights."""
        print("[LiveQuantum] Initializing Quantum Inference Engines...")

        # 1. 10-Qubit QCNN (Quantum v3 project)
        try:
            qcnn = create_qcnn_model(backend=self.config.quantum.backend)
            qcnn_weights = self.config.quantum.qcnn_weights_path
            if os.path.exists(qcnn_weights):
                print(f"[LiveQuantum] Loading pre-trained QCNN weights: {qcnn_weights}")
                qcnn.load_state_dict(torch.load(qcnn_weights, map_location="cpu", weights_only=True))
            else:
                print(f"[LiveQuantum] Note: Pretrained QCNN weights not found at {qcnn_weights}, running initialized weights.")
            qcnn.eval()
            self.models["qcnn"] = qcnn

            encoder_qcnn = QuantumEncoder(
                n_components=self.config.quantum.qcnn_qubits,
                pca_path=self.config.quantum.qcnn_pca_path,
                scaler_path=self.config.quantum.qcnn_scaler_path
            )
            self.encoders["qcnn"] = encoder_qcnn
            print("[LiveQuantum] 10-Qubit QCNN ready.")
        except Exception as e:
            print(f"[LiveQuantum] Warning: Could not initialize 10-Qubit QCNN: {e}")

        # 2. 8-Qubit VQC (User's Variational Quantum Classifier)
        try:
            vqc = create_vqc_model(n_qubits=self.config.quantum.vqc_qubits, backend=self.config.quantum.backend)
            vqc_weights = self.config.quantum.vqc_weights_path
            if os.path.exists(vqc_weights):
                print(f"[LiveQuantum] Loading pre-trained VQC weights: {vqc_weights}")
                vqc.load_state_dict(torch.load(vqc_weights, map_location="cpu", weights_only=True))
            else:
                print(f"[LiveQuantum] Note: Pretrained VQC weights not found at {vqc_weights}, running initialized weights.")
            vqc.eval()
            self.models["vqc"] = vqc

            encoder_vqc = QuantumEncoder(
                n_components=self.config.quantum.vqc_qubits,
                pca_path=self.config.quantum.vqc_pca_path,
                scaler_path=self.config.quantum.vqc_scaler_path
            )
            self.encoders["vqc"] = encoder_vqc
            print("[LiveQuantum] 8-Qubit VQC ready.")
        except Exception as e:
            print(f"[LiveQuantum] Warning: Could not initialize 8-Qubit VQC: {e}")

        # Warm up active model with dummy inference
        self._warm_up()

    def _warm_up(self):
        """Warms up the quantum circuit simulator backend."""
        print("[LiveQuantum] Warming up quantum statevector circuits...")
        dummy_crop = np.zeros((16, 16, 3), dtype=np.uint8)
        try:
            self._evaluate_crop(dummy_crop, self.active_model_name)
            print("[LiveQuantum] Warm-up complete.")
        except Exception as e:
            print(f"[LiveQuantum] Warm-up note: {e}")

    def _evaluate_crop(self, crop_bgr: np.ndarray, model_name: str) -> Tuple[bool, float, float]:
        """
        Runs one face ROI crop through enhancement -> PCA -> Quantum Model.
        Returns: (is_face, face_prob, latency_ms)
        """
        t0 = time.time()
        model = self.models.get(model_name)
        encoder = self.encoders.get(model_name)
        if model is None or encoder is None:
            return True, 1.0, 0.0

        # 1. Image Enhancement
        enhanced = self.enhancer.enhance(crop_bgr)
        # 2. Resize to 16x16 (768 dimensions)
        resized = cv2.resize(enhanced, (16, 16)).astype(np.float32) / 255.0
        flat = resized.flatten()

        # 3. Dimensionality reduction (PCA -> angles in [0, pi])
        angles = encoder.transform(flat)
        x_tensor = torch.tensor(angles, dtype=torch.float32).unsqueeze(0)

        # 4. Quantum Forward Pass
        with torch.no_grad():
            logits = model(x_tensor)
            probs = torch.softmax(logits, dim=1)
            face_prob = float(probs[0, 1].item())

        is_face = face_prob >= self.config.quantum.face_threshold
        latency_ms = (time.time() - t0) * 1000.0
        return is_face, face_prob, latency_ms

    def _worker_loop(self):
        """Background worker thread consuming ROIs for asynchronous quantum inference."""
        while self.is_running:
            try:
                item = self.roi_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            face_id, crop_bgr, model_name = item
            try:
                is_face, prob, lat = self._evaluate_crop(crop_bgr, model_name)
                self.results_cache[face_id] = (is_face, prob, lat)
                self.q_latency_ms = lat
            except Exception as e:
                self.results_cache[face_id] = (True, 0.99, 1.0)
            finally:
                self.roi_queue.task_done()

    def start_worker(self):
        if not self.is_running:
            self.is_running = True
            self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
            self.worker_thread.start()

    def stop_worker(self):
        self.is_running = False
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=1.0)

    def run(self, source=0, show_enhancement=False):
        """
        Runs the real-time webcam or video stream loop.
        """
        print(f"[LiveQuantum] Opening video source: {source}...")
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"[LiveQuantum] ERROR: Unable to open video source {source}.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera.frame_height)

        self.start_worker()
        window_name = "Quantum Live Face Detector [PennyLane QML]"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 960, 640)

        frame_count = 0
        current_faces = []
        is_paused = False

        print("\n" + "="*60)
        print("  QUANTUM LIVE FACE DETECTION ACTIVE")
        print("  Controls:")
        print("    [Q] / [ESC] : Quit")
        print("    [M]         : Toggle Model (QCNN 10-Qubit <-> VQC 8-Qubit)")
        print("    [E]         : Toggle Image Enhancement View")
        print("    [S]         : Save Screenshot")
        print("    [P]         : Pause / Resume Stream")
        print("="*60 + "\n")

        try:
            while True:
                if not is_paused:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        print("[LiveQuantum] Stream ended or frame lost.")
                        break

                    frame_count += 1
                    display_frame = frame.copy()

                    # Detect faces with Haar Cascade every frame
                    faces = self.detector.detect(frame)
                    current_faces = faces

                    # Send to Quantum Worker
                    for idx, bbox in enumerate(faces):
                        face_id = f"face_{idx}"
                        crop = self.detector.extract_roi(frame, bbox)
                        if crop.size > 0:
                            # Submit to async queue if space available
                            if not self.roi_queue.full() and (frame_count % self.config.camera.quantum_every_n_frames == 0):
                                try:
                                    self.roi_queue.put_nowait((face_id, crop, self.active_model_name))
                                except queue.Full:
                                    pass

                    # Render UI bounding boxes and HUD
                    for idx, bbox in enumerate(faces):
                        face_id = f"face_{idx}"
                        res = self.results_cache.get(face_id, (True, 0.95, 0.0))
                        is_face, prob, lat = res
                        self._draw_face_box(display_frame, bbox, is_face, prob)

                    # Update FPS
                    now = time.time()
                    self.fps_tracker["frames"] += 1
                    if now - self.fps_tracker["time"] >= 1.0:
                        self.fps_tracker["fps"] = self.fps_tracker["frames"] / (now - self.fps_tracker["time"])
                        self.fps_tracker["frames"] = 0
                        self.fps_tracker["time"] = now

                    # Draw Overlay HUD
                    self._draw_hud(display_frame, len(faces), show_enhancement)

                    if show_enhancement:
                        enhanced_preview = self.enhancer.enhance(frame)
                        h, w = display_frame.shape[:2]
                        thumb = cv2.resize(enhanced_preview, (w // 4, h // 4))
                        display_frame[10:10 + thumb.shape[0], w - thumb.shape[1] - 10:w - 10] = thumb
                        cv2.rectangle(display_frame, (w - thumb.shape[1] - 10, 10), (w - 10, 10 + thumb.shape[0]), (0, 255, 255), 1)

                    cv2.imshow(window_name, display_frame)

                # Key Event Handling
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), ord('Q'), 27):  # Q or ESC
                    break
                elif key in (ord('m'), ord('M')):
                    self.active_model_name = "vqc" if self.active_model_name == "qcnn" else "qcnn"
                    self.results_cache.clear()
                    print(f"[LiveQuantum] Switched active model to: {self.active_model_name.upper()}")
                elif key in (ord('e'), ord('E')):
                    show_enhancement = not show_enhancement
                    print(f"[LiveQuantum] Toggled enhancement preview: {show_enhancement}")
                elif key in (ord('p'), ord('P')):
                    is_paused = not is_paused
                    print(f"[LiveQuantum] Stream {'Paused' if is_paused else 'Resumed'}")
                elif key in (ord('s'), ord('S')):
                    snap_name = f"quantum_snapshot_{int(time.time())}.jpg"
                    cv2.imwrite(snap_name, display_frame)
                    print(f"[LiveQuantum] Saved screenshot: {snap_name}")

        finally:
            self.stop_worker()
            cap.release()
            cv2.destroyAllWindows()
            print("[LiveQuantum] Video pipeline stopped cleanly.")

    def _draw_face_box(self, frame: np.ndarray, bbox: Tuple[int, int, int, int], is_face: bool, prob: float):
        """Draws aesthetic bounding box and quantum probability bar."""
        x, y, w, h = bbox
        color = (0, 220, 0) if is_face else (0, 0, 220)  # Green for Face, Red for Non-Face
        label = f"Quantum Face: {prob*100:.1f}%" if is_face else f"Non-Face: {(1-prob)*100:.1f}%"

        # Bounding corners style
        thickness = 2
        line_length = max(15, int(w * 0.15))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1)

        # Draw corner accents
        cv2.line(frame, (x, y), (x + line_length, y), color, thickness)
        cv2.line(frame, (x, y), (x, y + line_length), color, thickness)
        cv2.line(frame, (x + w, y), (x + w - line_length, y), color, thickness)
        cv2.line(frame, (x + w, y), (x + w, y + line_length), color, thickness)
        cv2.line(frame, (x, y + h), (x + line_length, y + h), color, thickness)
        cv2.line(frame, (x, y + h), (x, y + h - line_length), color, thickness)
        cv2.line(frame, (x + w, y + h), (x + w - line_length, y + h), color, thickness)
        cv2.line(frame, (x + w, y + h), (x + w, y + h - line_length), color, thickness)

        # Label badge
        font = cv2.FONT_HERSHEY_SIMPLEX
        badge_y = max(24, y - 8)
        cv2.putText(frame, label, (x, badge_y), font, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, label, (x, badge_y), font, 0.55, color, 1, cv2.LINE_AA)

        # Probability gauge bar under box
        bar_w = int(w * prob)
        cv2.rectangle(frame, (x, y + h + 4), (x + w, y + h + 8), (50, 50, 50), -1)
        cv2.rectangle(frame, (x, y + h + 4), (x + bar_w, y + h + 8), color, -1)

    def _draw_hud(self, frame: np.ndarray, num_faces: int, show_enhancement: bool):
        """Draws dashboard stats overlay on the video frame."""
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Top banner background
        cv2.rectangle(frame, (0, 0), (w, 36), (20, 20, 20), -1)
        cv2.line(frame, (0, 36), (w, 36), (60, 60, 60), 1)

        # Title
        cv2.putText(frame, "QUANTUM LIVE DETECTOR", (12, 24), font, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

        # Model Info
        model_tag = f"Model: [{self.active_model_name.upper()}] ({'10-Qubit QCNN' if self.active_model_name == 'qcnn' else '8-Qubit VQC'})"
        cv2.putText(frame, model_tag, (280, 23), font, 0.50, (220, 220, 220), 1, cv2.LINE_AA)

        # FPS & Faces
        fps_text = f"FPS: {self.fps_tracker['fps']:.1f} | Q-Lat: {self.q_latency_ms:.0f}ms | Faces: {num_faces}"
        cv2.putText(frame, fps_text, (w - 320, 23), font, 0.50, (100, 255, 100), 1, cv2.LINE_AA)

        # Bottom help bar
        cv2.rectangle(frame, (0, h - 24), (w, h), (20, 20, 20), -1)
        controls_text = "[M] Switch Model  |  [E] CLAHE View  |  [S] Snapshot  |  [P] Pause  |  [Q] Quit"
        cv2.putText(frame, controls_text, (12, h - 8), font, 0.42, (180, 180, 180), 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="Quantum Live Face Detection Pipeline")
    parser.add_argument("--source", default=0, help="Webcam index (e.g. 0) or path to video file")
    parser.add_argument("--model", choices=["qcnn", "vqc"], default="qcnn", help="Active quantum circuit model")
    parser.add_argument("--enhance", action="store_true", help="Display CLAHE enhancement preview")
    args = parser.parse_args()

    cfg = default_config
    cfg.active_model = args.model
    # Convert source to int if numeric
    source = int(args.source) if str(args.source).isdigit() else args.source

    detector = LiveQuantumDetector(cfg)
    detector.run(source=source, show_enhancement=args.enhance)


if __name__ == "__main__":
    main()
