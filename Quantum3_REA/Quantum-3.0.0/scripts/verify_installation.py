"""Validate actual model loading and synthetic inference without using a camera."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.config import load_config
from app.recognition.engine import RecognitionEngine

engine = RecognitionEngine(load_config())
engine.load()
from src_v3 import face_classifier

assert face_classifier._classifier is not None, 'Face gate failed to load'
assert face_classifier._encoder is not None
model = engine.recognizer.ensemble
model_state = model.state_dict()
import torch
checkpoint = torch.load(ROOT / 'vendor/models/ensemble_qcnn.pth', map_location='cpu', weights_only=False)
state = checkpoint.get('model_state_dict', checkpoint)
missing = sorted(set(model_state) - set(state))
unexpected = sorted(set(state) - set(model_state))
assert not missing and not unexpected, (missing, unexpected)
samples = [np.zeros((80, 80, 3), np.uint8), np.random.default_rng(42).integers(0, 256, (80, 80, 3), dtype=np.uint8)]
embeddings = [engine._embed_roi(image) for image in samples]
for emb in embeddings:
    assert emb.shape == (512,) and np.isfinite(emb).all()
    assert abs(float(np.linalg.norm(emb)) - 1) < 1e-5
assert not np.allclose(*embeddings), 'Embedding is constant for tested inputs'
gate_results = [engine._is_face(image) for image in samples]
result = {
    'python': sys.version,
    'recognizer': type(engine.recognizer).__module__,
    'classifier_loaded': face_classifier._classifier is not None,
    'gate_results': gate_results,
    'embedding_shape': list(embeddings[0].shape),
    'embedding_norms': [float(np.linalg.norm(e)) for e in embeddings],
    'synthetic_pair_cosine': float(np.dot(*embeddings)),
    'checkpoint_missing_keys': missing,
    'checkpoint_unexpected_keys': unexpected,
    'enrolled_embeddings': engine.count(),
    'scope': 'Synthetic component validation. No live recognition or identity accuracy evaluation.',
}
output = ROOT / 'validation-models.json'
output.write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2))
