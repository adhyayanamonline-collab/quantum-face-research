"""Headless verification script for face_recognition_app (modeled after Quantum-3.0.0)."""
import os
import sys
import tempfile
import numpy as np

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

from app.config import load_config
from app.gate import FaceGate
from app.embedder import CustomFaceEmbedder
from app.database import FaceDatabase
from app.events import EventStore


def main():
    print("Running face_recognition_app selfcheck (zero pretrained models)...")
    cfg = load_config()
    gate = FaceGate(cfg)
    embedder = CustomFaceEmbedder(cfg)

    # Synthetic 240x240 BGR frame + dummy box
    dummy_bgr = np.zeros((240, 240, 3), dtype=np.uint8)
    enhanced, _ = gate.detect_candidates(dummy_bgr)
    is_face, cnn_prob, vqc_prob = gate.verify_face(enhanced, (40, 40, 128, 128))
    emb = embedder.extract_embedding(dummy_bgr, (40, 40, 128, 128))
    assert emb.shape == (128,), f"Unexpected embedding shape: {emb.shape}"

    # Verify DB & EventStore using a temporary directory
    with tempfile.TemporaryDirectory() as tmp:
        test_cfg = {
            "paths": {
                "database_path": os.path.join(tmp, "face_db.pkl"),
                "events_db_path": os.path.join(tmp, "events.db"),
            }
        }
        db = FaceDatabase(test_cfg)
        db.enroll("TestUser", [emb])
        matched_name, sim = db.match(emb, threshold=0.85)
        assert matched_name == "TestUser" and sim > 0.99

        events = EventStore(test_cfg)
        events.log("ALLOWED", matched_name, sim, cnn_prob, vqc_prob)

    print(f"Stage 1 Gate OK (dummy cnn_prob={cnn_prob:.4f}, is_face={is_face}, vqc_prob={vqc_prob})")
    print(f"Stage 2 CustomEmbedder ({embedder.mode}) OK (shape={emb.shape}, norm={np.linalg.norm(emb):.4f})")
    print("Database + EventStore OK")
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
