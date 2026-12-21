"""
Live Camera Quantum Face Detection Test using Native Windows MediaCapture & RTX GPU.
Captures live webcam stream, processes through Quantum VQC pipeline, and displays results.
"""

import os
import sys
import time
import subprocess
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# Add package path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quantum_live_detector.preprocessing import ImageEnhancer, QuantumEncoder
from quantum_live_detector.quantum_circuits import create_vqc_model

def capture_webcam_frame(output_path="cam_snapshot.jpg") -> bool:
    """Captures a frame from the webcam using Windows native MediaCapture."""
    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy", "Bypass",
        "-File", os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_cam.ps1")
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return os.path.exists(output_path) and os.path.getsize(output_path) > 1000

def test_live_camera(
    model_path="quantum_live_detector/models/vqc_classifier_scratch.pth",
    pca_path="quantum_live_detector/models/pca_vqc_scratch.pkl",
    scaler_path="quantum_live_detector/models/scaler_vqc_scratch.pkl",
    output_result="live_quantum_result.jpg"
):
    print("=" * 65)
    print("      LIVE CAMERA QUANTUM FACE DETECTOR (RTX 3050 ACCELERATED)")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Hardware] Compute Device: {device}")
    if torch.cuda.is_available():
        print(f"[Hardware] GPU: {torch.cuda.get_device_name(0)}")

    # 1. Load Model & Preprocessing
    print("\n[1/3] Loading Trained Quantum Model and Scaler...")
    encoder = QuantumEncoder(n_components=8)
    encoder.load(pca_path, scaler_path)

    model = create_vqc_model(n_qubits=8).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    enhancer = ImageEnhancer()
    print("  [OK] Model and Encoder loaded.")

    # 2. Capture Frame from Live Camera
    print("\n[2/3] Activating Integrated Webcam and capturing live frame...")
    snapshot_path = "cam_snapshot.jpg"
    success = capture_webcam_frame(snapshot_path)
    if not success:
        print("  [ERROR] Could not capture frame from webcam.")
        return

    print("  [OK] Frame captured successfully from webcam!")

    # 3. Process with Quantum Circuit
    print("\n[3/3] Running Quantum Circuit Inference on Live Frame...")
    img = Image.open(snapshot_path).convert("RGB")
    w, h = img.size

    # Define ROI (center face region)
    box_size = int(min(w, h) * 0.65)
    cx, cy = w // 2, h // 2
    x1, y1 = cx - box_size // 2, cy - box_size // 2
    x2, y2 = cx + box_size // 2, cy + box_size // 2
    crop = img.crop((x1, y1, x2, y2))

    # Preprocess ROI
    enhanced = enhancer.enhance(np.array(crop))
    resized = np.array(Image.fromarray(enhanced).resize((16, 16), Image.Resampling.BILINEAR))
    flat = resized.flatten().astype(np.float32) / 255.0

    # Encode to Quantum Angles
    angles = encoder.transform(flat)

    # Quantum Forward Pass
    x_tensor = torch.tensor(angles, dtype=torch.float32, device=device).unsqueeze(0)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(x_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    latency_ms = (time.perf_counter() - t0) * 1000

    pred_class = int(np.argmax(probs))
    p_nonface = float(probs[0] * 100)
    p_face = float(probs[1] * 100)
    is_face = (pred_class == 1)

    print("\n" + "=" * 65)
    print("                    LIVE DETECTION RESULTS")
    print("=" * 65)
    print(f"  Live Target:       {'FACE DETECTED' if is_face else 'NON-FACE'}")
    print(f"  Face Confidence:   {p_face:.2f}%")
    print(f"  Non-Face Prob:     {p_nonface:.2f}%")
    print(f"  Quantum Latency:   {latency_ms:.2f} ms")
    print(f"  Quantum Angles:    [{', '.join([f'{a:.2f}' for a in angles])}] rad")
    print("=" * 65)

    # Draw HUD and Annotation on the frame
    draw = ImageDraw.Draw(img)
    color = (0, 255, 0) if is_face else (255, 60, 60)

    # Draw bounding box
    for i in range(4):
        draw.rectangle([x1 - i, y1 - i, x2 + i, y2 + i], outline=color)

    # Corner brackets for modern HUD look
    c_len = 30
    for offset in range(3):
        # Top-left
        draw.line([(x1-offset, y1-offset), (x1-offset + c_len, y1-offset)], fill=color, width=3)
        draw.line([(x1-offset, y1-offset), (x1-offset, y1-offset + c_len)], fill=color, width=3)
        # Top-right
        draw.line([(x2+offset, y1-offset), (x2+offset - c_len, y1-offset)], fill=color, width=3)
        draw.line([(x2+offset, y1-offset), (x2+offset, y1-offset + c_len)], fill=color, width=3)
        # Bottom-left
        draw.line([(x1-offset, y2+offset), (x1-offset + c_len, y2+offset)], fill=color, width=3)
        draw.line([(x1-offset, y2+offset), (x1-offset, y2+offset - c_len)], fill=color, width=3)
        # Bottom-right
        draw.line([(x2+offset, y2+offset), (x2+offset - c_len, y2+offset)], fill=color, width=3)
        draw.line([(x2+offset, y2+offset), (x2+offset, y2+offset - c_len)], fill=color, width=3)

    # Draw HUD Banner
    draw.rectangle([x1, y1 - 36, x2, y1], fill=(20, 20, 20))
    label = f"Quantum VQC: {'FACE' if is_face else 'NON-FACE'} ({p_face:.1f}%)"
    draw.text((x1 + 10, y1 - 28), label, fill=color)

    # Top overlay bar
    draw.rectangle([0, 0, w, 40], fill=(15, 15, 20))
    draw.text((15, 12), f"QUANTUM LIVE DETECTOR | 8-QUBIT VQC | RTX 3050 GPU ({latency_ms:.1f}ms)", fill=(0, 230, 255))

    img.save(output_result, quality=95)
    print(f"\n[Saved] Annotated live detection saved to: {output_result}")
    return is_face, p_face, latency_ms

if __name__ == "__main__":
    test_live_camera()
