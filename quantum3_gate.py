"""Quantum 3 pretrained crop classification and optional classical head training."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "Quantum3_REA" / "Quantum-3.0.0" / "vendor"
sys.path.insert(0, str(VENDOR))
from src.face_detection import FaceDetector
from src.preprocessing import FacePreprocessor
from src.quantum_encoding import QuantumEncoder
from src.qcnn_architecture import QCNN

BASE = VENDOR / "models" / "qcnn_classifier.pth"
TUNED = ROOT / "models_10q" / "quantum3_tuned.pth"


class Quantum3Gate:
    def __init__(self, weights=BASE):
        self.detector = FaceDetector()
        self.pre = FacePreprocessor()
        self.encoder = QuantumEncoder()
        self.model = QCNN()
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.eval()

    def angles(self, crop):
        pixels = self.pre.preprocess(crop).flatten()
        reduced = self.encoder.reduce_dimensions(pixels)
        return torch.as_tensor(self.encoder.encode_ry_rz(reduced), dtype=torch.float32)

    @torch.no_grad()
    def classify(self, crop, threshold=0.5):
        # Raise on failure instead of accepting an unclassified crop.
        logits = self.model(self.angles(crop)[None, :])
        prob = logits.softmax(1)[0, 1].item()
        if not np.isfinite(prob):
            raise ValueError("Invalid classifier output")
        return prob >= threshold, prob, 1 - prob

    def crops(self, image):
        for x, y, w, h in self.detector.detect_faces(image):
            yield (x, y, w, h), image[y:y+h, x:x+w]

    def tune(self, dataset, epochs):
        # Freeze the original PCA, scaler and quantum circuit. Cache one
        # measured expectation per training crop for all subsequent epochs.
        rows, labels = [], []
        for label, folder in enumerate(("nonfaces", "faces")):
            directory = dataset / folder
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            for path in sorted(directory.iterdir()):
                if path.suffix.lower() not in {".jpg", ".png", ".jpeg", ".bmp"}:
                    continue
                image = cv2.imread(str(path))
                if image is None:
                    continue
                crop = max(self.crops(image), key=lambda item: item[0][2]*item[0][3], default=None)
                if crop is None and label:
                    continue
                rows.append(self.angles(crop[1] if crop else image))
                labels.append(label)
        if min(labels.count(0), labels.count(1)) < 5:
            raise ValueError("Need at least five usable samples per class after detection")
        with torch.no_grad():
            features = torch.cat([self.model.qlayer(x) for x in torch.stack(rows).split(32)])
        return self.fit_head(features, torch.tensor(labels), epochs)

    def fit_head(self, features, labels, epochs, output=TUNED):
        train, val = train_test_split(np.arange(len(labels)), stratify=labels.numpy(),
                                      test_size=0.2, random_state=42)
        head = torch.nn.Sequential(self.model.fc1, self.model.leaky_relu, self.model.fc2)
        opt = torch.optim.Adam(head.parameters(), lr=0.001)
        rng = np.random.default_rng(42)
        best = float("inf")
        for epoch in range(epochs):
            rng.shuffle(train)
            for start in range(0, len(train), 32):
                idx = train[start:start+32]
                loss = torch.nn.functional.cross_entropy(head(features[idx]), labels[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                logits = head(features[val])
                score = torch.nn.functional.cross_entropy(logits, labels[val]).item()
                print(f"Epoch {epoch+1} validation loss {score:.5f}")
                if score < best:
                    best = score
                    output.parent.mkdir(exist_ok=True, parents=True)
                    torch.save(self.model.state_dict(), output)
                    print("Saved", output, confusion_matrix(labels[val], logits.argmax(1)))
        if not np.isfinite(best):
            raise ValueError("No valid validation result")
        self.model.load_state_dict(torch.load(output, weights_only=True, map_location="cpu"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", type=Path, help="Detect and classify each candidate in a photograph")
    mode.add_argument("--crop", type=Path, help="Classify a single previously cropped region")
    mode.add_argument("--tune", type=Path, help="Dataset directory containing faces and nonfaces")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--weights", type=Path, default=BASE)
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("epochs must be positive")
    gate = Quantum3Gate(args.weights)
    if args.tune:
        gate.tune(args.tune, args.epochs)
        return
    image = cv2.imread(str(args.image or args.crop))
    if image is None:
        parser.error("Cannot read input image")
    candidates = list(gate.crops(image)) if args.image else [("crop", image)]
    if not candidates:
        print("No Haar face candidates found")
    for box, crop in candidates:
        accepted, probability, _ = gate.classify(crop)
        print(box, "face" if accepted else "non-face", f"P(face)={probability:.6f}")


if __name__ == "__main__":
    main()
