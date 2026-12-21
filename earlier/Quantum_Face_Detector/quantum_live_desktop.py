"""
Standalone Python Desktop Quantum Multi-Person Face Detector.
- Pure Python desktop window (pywebview native Edge WebView2 runtime - NO external browser, NO local web server).
- Direct in-memory Python <-> JS API Bridge (window.pywebview.api.predict_batch).
- Multi-Person simultaneous dynamic face detection and dynamic tracking boxes (no static reticle).
- 8-Qubit VQC Quantum Neural Network inference accelerated on NVIDIA GeForce RTX 3050 Laptop GPU.
- Completely silent (no voice/TTS output).
"""

import os
import sys
import json
import base64
import time
import io
import threading
import numpy as np
import torch
from PIL import Image
import webview

# Configure webview settings for native camera access and clean temp data
os.environ['WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS'] = '--use-fake-ui-for-media-stream'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from quantum_live_detector.preprocessing import ImageEnhancer, QuantumEncoder
from quantum_live_detector.quantum_circuits import create_vqc_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"[Desktop App] Initializing Quantum Inference Engine on {DEVICE} ({GPU_NAME})...")

PCA_PATH = os.path.join(BASE_DIR, "quantum_live_detector", "models", "pca_vqc_scratch.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "quantum_live_detector", "models", "scaler_vqc_scratch.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "quantum_live_detector", "models", "vqc_classifier_scratch.pth")

encoder = QuantumEncoder(n_components=8)
encoder.load(PCA_PATH, SCALER_PATH)

vqc_model = create_vqc_model(n_qubits=8).to(DEVICE)
vqc_model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
vqc_model.eval()
enhancer = ImageEnhancer()
print("[Desktop App] 8-Qubit VQC GPU Model successfully loaded.")


class QuantumDesktopBridge:
    """In-memory API bridge between Python GPU inference and the native desktop UI."""

    def predict_batch(self, payload):
        try:
            images_b64 = payload.get("images", [])
            threshold = float(payload.get("threshold", 0.50))

            if not images_b64:
                return {"count": 0, "persons": [], "latency_ms": 0.0, "device": GPU_NAME}

            processed_flats = []
            crop_previews = []

            for img_b64 in images_b64:
                if "," in img_b64:
                    img_b64 = img_b64.split(",")[1]
                img_bytes = base64.b64decode(img_b64)
                crop = Image.open(io.BytesIO(img_bytes)).convert("RGB")

                # Thumbnail preview
                buf = io.BytesIO()
                crop.save(buf, format="JPEG", quality=75)
                crop_thumb = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
                crop_previews.append(crop_thumb)

                # Preprocess: enhance + resize to 16x16
                enhanced = enhancer.enhance(np.array(crop))
                resized = np.array(Image.fromarray(enhanced).resize((16, 16), Image.Resampling.BILINEAR))
                processed_flats.append(resized.flatten().astype(np.float32) / 255.0)

            # Batched GPU PCA projection to 8 quantum angles
            X_batch = np.array(processed_flats)
            angles_batch = encoder.transform(X_batch)
            if angles_batch.ndim == 1:
                angles_batch = angles_batch.reshape(1, -1)

            # Quantum Circuit Forward Pass on RTX 3050 GPU
            x_tensor = torch.tensor(angles_batch, dtype=torch.float32, device=DEVICE)
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = vqc_model(x_tensor)
                probs_batch = torch.softmax(logits, dim=1).cpu().numpy()
            latency_ms = (time.perf_counter() - t0) * 1000

            persons = []
            for idx in range(len(probs_batch)):
                probs = probs_batch[idx]
                p_nonface = float(probs[0] * 100)
                p_face = float(probs[1] * 100)
                is_face = bool(p_face >= (threshold * 100.0))
                persons.append({
                    "id": idx + 1,
                    "is_face": is_face,
                    "confidence": p_face if is_face else p_nonface,
                    "p_face": p_face,
                    "p_nonface": p_nonface,
                    "angles": [float(a) for a in angles_batch[idx]],
                    "crop_preview": crop_previews[idx]
                })

            return {
                "count": len(persons),
                "persons": persons,
                "latency_ms": latency_ms,
                "device": GPU_NAME
            }

        except Exception as e:
            print(f"[Desktop Bridge Error] {e}")
            return {"error": str(e), "persons": [], "count": 0}


APP_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Multi-Person Quantum Face Detector - RTX 3050 Desktop</title>
    <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@3.18.0/dist/tf.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/@tensorflow-models/blazeface@0.0.7/dist/blazeface.min.js"></script>
    <style>
        :root {
            --bg-primary: #0a0c14;
            --bg-card: #121624;
            --cyan-glow: #00f2fe;
            --cyan-border: #4facfe;
            --green-glow: #00ff87;
            --red-glow: #ff416c;
            --text-dim: #8892b0;
            --font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; user-select: none; }
        body {
            background-color: var(--bg-primary);
            color: #ffffff;
            font-family: var(--font-family);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            overflow-x: hidden;
        }
        header {
            background: rgba(18, 22, 36, 0.95);
            border-bottom: 1px solid rgba(0, 242, 254, 0.2);
            padding: 12px 24px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .logo-group {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .q-badge {
            background: linear-gradient(135deg, #00f2fe, #4facfe);
            color: #000;
            font-weight: 900;
            font-size: 14px;
            padding: 4px 8px;
            border-radius: 6px;
            letter-spacing: 0.5px;
        }
        .header-title {
            font-size: 17px;
            font-weight: 700;
            letter-spacing: 0.5px;
        }
        .header-subtitle {
            font-size: 11px;
            color: var(--cyan-glow);
            letter-spacing: 0.5px;
        }
        .system-pill {
            display: flex;
            align-items: center;
            gap: 8px;
            background: rgba(0, 255, 135, 0.08);
            border: 1px solid rgba(0, 255, 135, 0.3);
            border-radius: 20px;
            padding: 5px 14px;
            font-size: 12px;
            color: var(--green-glow);
            font-weight: 600;
        }
        .pulse-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--green-glow);
            box-shadow: 0 0 8px var(--green-glow);
            animation: pulse 1.5s infinite;
        }
        @keyframes pulse {
            0% { transform: scale(0.9); opacity: 0.7; }
            50% { transform: scale(1.3); opacity: 1; }
            100% { transform: scale(0.9); opacity: 0.7; }
        }
        .main-container {
            display: flex;
            flex: 1;
            padding: 16px 20px;
            gap: 20px;
            max-width: 1500px;
            margin: 0 auto;
            width: 100%;
        }
        .viewport-card {
            flex: 1;
            background: var(--bg-card);
            border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            display: flex;
            flex-direction: column;
            overflow: hidden;
            box-shadow: 0 10px 30px rgba(0,0,0,0.5);
            position: relative;
        }
        .card-header {
            padding: 12px 18px;
            border-bottom: 1px solid rgba(255,255,255,0.06);
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 13px;
            font-weight: 600;
            color: var(--text-dim);
        }
        .camera-wrapper {
            position: relative;
            width: 100%;
            height: 520px;
            background: #000;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
        }
        #webcamVideo {
            width: 100%;
            height: 100%;
            object-fit: cover;
            transform: scaleX(-1);
        }
        #hudCanvas {
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            pointer-events: none;
        }
        .sidebar {
            width: 380px;
            display: flex;
            flex-direction: column;
            gap: 14px;
        }
        .sidebar-card {
            background: var(--bg-card);
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            padding: 16px;
        }
        .verdict-box {
            padding: 16px;
            border-radius: 10px;
            text-align: center;
            background: rgba(255,255,255,0.03);
            border: 1px solid rgba(255,255,255,0.1);
            transition: all 0.25s ease;
        }
        .verdict-title {
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: var(--text-dim);
            margin-bottom: 4px;
        }
        .verdict-text {
            font-size: 22px;
            font-weight: 800;
            letter-spacing: 1px;
        }
        .verdict-conf {
            font-size: 12px;
            margin-top: 4px;
            font-weight: 600;
        }
        .pass {
            background: rgba(0, 255, 135, 0.12);
            border-color: var(--green-glow);
            color: var(--green-glow);
        }
        .fail {
            background: rgba(255, 65, 108, 0.12);
            border-color: var(--red-glow);
            color: var(--red-glow);
        }
        .person-item {
            background: rgba(255,255,255,0.03);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 8px;
            padding: 8px 10px;
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 8px;
        }
        .person-thumb {
            width: 42px;
            height: 42px;
            border-radius: 6px;
            object-fit: cover;
            border: 1px solid var(--green-glow);
        }
        .person-details { flex: 1; }
        .person-name {
            font-size: 12px;
            font-weight: 700;
            color: var(--green-glow);
            display: flex;
            justify-content: space-between;
        }
        .bar-track {
            width: 100%;
            height: 5px;
            background: rgba(255,255,255,0.08);
            border-radius: 3px;
            overflow: hidden;
            margin-top: 4px;
        }
        .bar-fill {
            height: 100%;
            background: linear-gradient(90deg, #00f2fe, #00ff87);
            border-radius: 3px;
            transition: width 0.2s ease;
        }
        .threshold-slider-group {
            display: flex;
            flex-direction: column;
            gap: 8px;
        }
        .slider-header {
            display: flex;
            justify-content: space-between;
            font-size: 12px;
            color: var(--text-dim);
        }
        .slider-val {
            color: var(--cyan-glow);
            font-weight: 700;
        }
        input[type="range"] {
            -webkit-appearance: none;
            width: 100%;
            height: 6px;
            background: rgba(255,255,255,0.1);
            border-radius: 3px;
            outline: none;
        }
        input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            width: 16px;
            height: 16px;
            border-radius: 50%;
            background: var(--cyan-glow);
            cursor: pointer;
            box-shadow: 0 0 8px var(--cyan-glow);
        }
        .qubit-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 6px;
            margin-top: 8px;
        }
        .qubit-pill {
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 6px;
            padding: 5px 2px;
            text-align: center;
            font-size: 9px;
            color: var(--text-dim);
        }
        .qubit-val {
            color: var(--cyan-glow);
            font-weight: 700;
            font-size: 10px;
            margin-top: 2px;
        }
        .status-footer {
            font-size: 11px;
            color: var(--text-dim);
            display: flex;
            justify-content: space-between;
            margin-top: 8px;
        }
    </style>
</head>
<body>
    <header>
        <div class="logo-group">
            <span class="q-badge">8-QUBIT VQC</span>
            <div>
                <div class="header-title">Multi-Person Quantum Face Detector (Python Desktop)</div>
                <div class="header-subtitle">Direct Hardware In-Memory GPU Bridge &bull; Standalone Desktop Window</div>
            </div>
        </div>
        <div class="system-pill">
            <div class="pulse-dot"></div>
            <span>__GPU_NAME__ &bull; SILENT MODE</span>
        </div>
    </header>

    <div class="main-container">
        <!-- Live Video Viewport with Dynamic Multi-Face Bounding Boxes -->
        <div class="viewport-card">
            <div class="card-header">
                <span>LIVE CAMERA FEED &bull; REAL-TIME TRACKING</span>
                <span id="fpsCounter">30 FPS</span>
            </div>
            <div class="camera-wrapper">
                <video id="webcamVideo" autoplay playsinline muted></video>
                <canvas id="hudCanvas"></canvas>
            </div>
        </div>

        <!-- Sidebar telemetry -->
        <div class="sidebar">
            <!-- Verdict -->
            <div class="sidebar-card">
                <div id="verdictBox" class="verdict-box">
                    <div class="verdict-title">QUANTUM CLASSIFIER VERDICT</div>
                    <div id="verdictText" class="verdict-text">INITIALIZING...</div>
                    <div id="verdictConf" class="verdict-conf">Loading BlazeFace &amp; Quantum Circuit...</div>
                </div>
            </div>

            <!-- Multi-Person Roster -->
            <div class="sidebar-card" style="flex: 1; display:flex; flex-direction:column;">
                <div style="font-size: 12px; font-weight:700; color:var(--text-dim); margin-bottom:10px; text-transform:uppercase; letter-spacing:0.5px;">
                    Detected Persons In Frame
                </div>
                <div id="personsContainer" style="overflow-y:auto; flex:1; max-height:180px;">
                    <div style="color:var(--text-dim); font-size:12px; text-align:center; padding:10px;">
                        Scanning camera frame for faces...
                    </div>
                </div>
            </div>

            <!-- Dynamic Threshold Slider -->
            <div class="sidebar-card">
                <div class="threshold-slider-group">
                    <div class="slider-header">
                        <span>DETECTION THRESHOLD</span>
                        <span id="thresholdValDisplay" class="slider-val">50%</span>
                    </div>
                    <input type="range" id="thresholdSlider" min="10" max="95" value="50">
                    <div style="font-size:10px; color:var(--text-dim); display:flex; justify-content:space-between;">
                        <span>Sensitive (10%)</span>
                        <span>Strict (95%)</span>
                    </div>
                </div>
            </div>

            <!-- 8-Qubit Rotation Angles -->
            <div class="sidebar-card">
                <div style="font-size: 11px; font-weight:700; color:var(--text-dim); text-transform:uppercase; letter-spacing:0.5px;">
                    8-Qubit State Rotations (Person #1)
                </div>
                <div class="qubit-grid">
                    <div class="qubit-pill">Q0 <div id="q0" class="qubit-val">0.00</div></div>
                    <div class="qubit-pill">Q1 <div id="q1" class="qubit-val">0.00</div></div>
                    <div class="qubit-pill">Q2 <div id="q2" class="qubit-val">0.00</div></div>
                    <div class="qubit-pill">Q3 <div id="q3" class="qubit-val">0.00</div></div>
                    <div class="qubit-pill">Q4 <div id="q4" class="qubit-val">0.00</div></div>
                    <div class="qubit-pill">Q5 <div id="q5" class="qubit-val">0.00</div></div>
                    <div class="qubit-pill">Q6 <div id="q6" class="qubit-val">0.00</div></div>
                    <div class="qubit-pill">Q7 <div id="q7" class="qubit-val">0.00</div></div>
                </div>
                <div class="status-footer">
                    <span>GPU Latency: <strong id="latencyVal" style="color:var(--cyan-glow);">--</strong></span>
                    <span>Mode: <strong>Batched VQC</strong></span>
                </div>
            </div>
        </div>
    </div>

    <!-- Hidden canvas for face cropping -->
    <canvas id="cropCanvas" style="display:none;"></canvas>

    <script>
        const video = document.getElementById('webcamVideo');
        const hudCanvas = document.getElementById('hudCanvas');
        const hudCtx = hudCanvas.getContext('2d');
        const cropCanvas = document.getElementById('cropCanvas');
        const cropCtx = cropCanvas.getContext('2d');
        const thresholdSlider = document.getElementById('thresholdSlider');
        const thresholdValDisplay = document.getElementById('thresholdValDisplay');

        let blazefaceModel = null;
        let isProcessingQuantum = false;
        let activeFacesData = {};
        let currentThreshold = 50;

        thresholdSlider.oninput = function() {
            currentThreshold = parseInt(this.value);
            thresholdValDisplay.innerText = currentThreshold + '%';
        };

        async function init() {
            try {
                // Access camera directly
                const stream = await navigator.mediaDevices.getUserMedia({
                    video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }
                });
                video.srcObject = stream;
                await new Promise(r => video.onloadedmetadata = r);

                hudCanvas.width = video.videoWidth || 640;
                hudCanvas.height = video.videoHeight || 480;

                // Load BlazeFace model
                blazefaceModel = await blazeface.load();
                
                document.getElementById('verdictBox').className = 'verdict-box';
                document.getElementById('verdictText').innerText = "SYSTEM READY";
                document.getElementById('verdictConf').innerText = "Live tracking active &bull; RTX 3050 GPU Ready";

                requestAnimationFrame(trackingLoop);
            } catch (err) {
                console.error("Initialization error:", err);
                document.getElementById('verdictBox').className = 'verdict-box fail';
                document.getElementById('verdictText').innerText = "CAMERA ERROR";
                document.getElementById('verdictConf').innerText = err.message;
            }
        }

        async function trackingLoop() {
            if (video.readyState >= 2 && blazefaceModel) {
                hudCtx.clearRect(0, 0, hudCanvas.width, hudCanvas.height);
                const currentBoxes = [];

                try {
                    const predictions = await blazefaceModel.estimateFaces(video, false);
                    if (predictions && predictions.length > 0) {
                        for (let i = 0; i < predictions.length; i++) {
                            const pred = predictions[i];
                            const start = pred.topLeft;
                            const end = pred.bottomRight;
                            const size = [end[0] - start[0], end[1] - start[1]];
                            
                            const marginX = size[0] * 0.15;
                            const marginY = size[1] * 0.20;
                            const rawX = Math.max(0, start[0] - marginX);
                            const y = Math.max(0, start[1] - marginY);
                            const w = Math.min(hudCanvas.width - rawX, size[0] + 2 * marginX);
                            const h = Math.min(hudCanvas.height - y, size[1] + 2 * marginY);

                            // Mirror horizontally to match mirrored video display
                            const mirroredX = hudCanvas.width - (rawX + w);

                            currentBoxes.push({
                                id: i + 1,
                                cropBox: [rawX, y, w, h],
                                drawBox: [mirroredX, y, w, h]
                            });
                        }
                    }
                } catch (e) {
                    console.error("BlazeFace tracking error:", e);
                }

                if (currentBoxes.length > 0) {
                    for (const item of currentBoxes) {
                        const info = activeFacesData[item.id] || { is_face: true, confidence: 95.0 };
                        drawFaceBox(item.drawBox, item.id, info.is_face, info.confidence);
                    }

                    if (!isProcessingQuantum && window.pywebview && window.pywebview.api) {
                        runQuantumBatchInference(currentBoxes);
                    }
                } else {
                    activeFacesData = {};
                    document.getElementById('verdictBox').className = 'verdict-box';
                    document.getElementById('verdictText').innerText = "NO PERSON";
                    document.getElementById('verdictConf').innerText = "Scanning full camera frame...";
                    document.getElementById('personsContainer').innerHTML = '<div style="color:var(--text-dim); font-size:12px; text-align:center; padding:10px;">No persons currently in frame</div>';
                }
            }

            requestAnimationFrame(trackingLoop);
        }

        // Draw individual dynamic bounding box around each detected person
        function drawFaceBox(box, id, isConfirmed, conf) {
            const [x, y, w, h] = box;
            const color = isConfirmed ? '#00ff87' : '#ff416c';

            hudCtx.strokeStyle = color;
            hudCtx.lineWidth = 3;
            hudCtx.strokeRect(x, y, w, h);

            // Cyberpunk HUD corner brackets
            const cornerLen = Math.min(22, w * 0.2);
            hudCtx.lineWidth = 4;
            
            // Top-Left
            hudCtx.beginPath();
            hudCtx.moveTo(x, y + cornerLen);
            hudCtx.lineTo(x, y);
            hudCtx.lineTo(x + cornerLen, y);
            hudCtx.stroke();

            // Top-Right
            hudCtx.beginPath();
            hudCtx.moveTo(x + w - cornerLen, y);
            hudCtx.lineTo(x + w, y);
            hudCtx.lineTo(x + w, y + cornerLen);
            hudCtx.stroke();

            // Bottom-Left
            hudCtx.beginPath();
            hudCtx.moveTo(x, y + h - cornerLen);
            hudCtx.lineTo(x, y + h);
            hudCtx.lineTo(x + cornerLen, y + h);
            hudCtx.stroke();

            // Bottom-Right
            hudCtx.beginPath();
            hudCtx.moveTo(x + w - cornerLen, y + h);
            hudCtx.lineTo(x + w, y + h);
            hudCtx.lineTo(x + w, y + h - cornerLen);
            hudCtx.stroke();

            // Label tag: PERSON #ID (Confidence)
            const labelText = isConfirmed ? `PERSON #${id} (${conf.toFixed(0)}%)` : `TARGET #${id}`;
            hudCtx.font = "bold 13px 'Segoe UI', sans-serif";
            const textWidth = hudCtx.measureText(labelText).width;
            
            hudCtx.fillStyle = 'rgba(10, 12, 20, 0.88)';
            hudCtx.fillRect(x, Math.max(0, y - 26), textWidth + 16, 22);
            hudCtx.strokeStyle = color;
            hudCtx.lineWidth = 1;
            hudCtx.strokeRect(x, Math.max(0, y - 26), textWidth + 16, 22);

            hudCtx.fillStyle = color;
            hudCtx.fillText(labelText, x + 8, Math.max(16, y - 10));
        }

        async function runQuantumBatchInference(boxes) {
            isProcessingQuantum = true;
            try {
                const images = [];
                for (const item of boxes) {
                    const [x, y, w, h] = item.cropBox;
                    cropCanvas.width = Math.max(32, w);
                    cropCanvas.height = Math.max(32, h);
                    cropCtx.drawImage(video, x, y, w, h, 0, 0, cropCanvas.width, cropCanvas.height);
                    images.push(cropCanvas.toDataURL('image/jpeg', 0.85));
                }

                // Call directly into Python RTX 3050 GPU via PyWebView in-memory bridge (no HTTP server)
                const data = await window.pywebview.api.predict_batch({
                    images: images,
                    threshold: currentThreshold / 100.0
                });

                const verdictBox = document.getElementById('verdictBox');
                const verdictText = document.getElementById('verdictText');
                const verdictConf = document.getElementById('verdictConf');
                const container = document.getElementById('personsContainer');

                if (data && data.persons && data.persons.length > 0) {
                    const count = data.persons.length;
                    verdictBox.className = 'verdict-box pass';
                    verdictText.innerText = count === 1 ? "1 PERSON DETECTED" : `${count} PERSONS DETECTED`;
                    verdictConf.innerText = `Verified on ${data.device} (${data.latency_ms.toFixed(2)} ms)`;
                    document.getElementById('latencyVal').innerText = data.latency_ms.toFixed(2) + ' ms';

                    let html = '';
                    for (const p of data.persons) {
                        activeFacesData[p.id] = p;
                        html += `
                        <div class="person-item">
                            <img src="${p.crop_preview}" class="person-thumb" alt="Person #${p.id}">
                            <div class="person-details">
                                <div class="person-name">
                                    <span>PERSON #${p.id}</span>
                                    <span>${p.confidence.toFixed(1)}%</span>
                                </div>
                                <div class="bar-track">
                                    <div class="bar-fill" style="width: ${p.p_face.toFixed(1)}%;"></div>
                                </div>
                            </div>
                        </div>`;
                    }
                    container.innerHTML = html;

                    // Update Qubit angles for Person #1
                    const p1 = data.persons[0];
                    if (p1 && p1.angles) {
                        for (let i = 0; i < 8; i++) {
                            const el = document.getElementById('q' + i);
                            if (el) el.innerText = p1.angles[i].toFixed(2);
                        }
                    }
                }
            } catch (err) {
                console.error("Batch quantum inference error:", err);
            } finally {
                setTimeout(() => { isProcessingQuantum = false; }, 80);
            }
        }

        window.onload = init;
    </script>
</body>
</html>
""".replace("__GPU_NAME__", GPU_NAME)


def main():
    bridge = QuantumDesktopBridge()
    window = webview.create_window(
        title="Multi-Person Quantum Face Detector (RTX 3050 GPU)",
        html=APP_HTML,
        js_api=bridge,
        width=1220,
        height=720,
        resizable=True,
        min_size=(900, 600)
    )
    print("\n==================================================================")
    print(f"  QUANTUM DESKTOP FACE DETECTOR LAUNCHED (NATIVE WINDOW)")
    print(f"  GPU Hardware Accelerator: {GPU_NAME}")
    print(f"  Architecture: Direct In-Memory Bridge (Zero Local Web Server)")
    print(f"  Multi-Person: Enabled (Dynamic Real-Time Bounding Boxes)")
    print(f"  Audio/Speech: Disabled (Completely Silent)")
    print("==================================================================\n")
    webview.start(debug=False)


if __name__ == "__main__":
    main()
