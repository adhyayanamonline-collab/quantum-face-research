"""Explicitly enroll an identity from one or more face images; raw images are not stored."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from quantum_live_detector.secure_identity import EncryptedIdentityStore, normalize


BASE = Path(__file__).resolve().parent
MODELS = BASE / "quantum_live_detector" / "models"


def embedding(recognizer, detector, image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    detector.setInputSize((image.shape[1], image.shape[0]))
    _, faces = detector.detect(image)
    if faces is None or len(faces) != 1:
        raise ValueError(f"Expected exactly one face in {image_path}")
    aligned = recognizer.alignCrop(image, faces[0])
    return normalize(recognizer.feature(aligned).reshape(-1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--image", type=Path, action="append", required=True)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--database", type=Path, default=BASE / "private" / "identities.enc")
    args = parser.parse_args()
    detector = cv2.FaceDetectorYN.create(str(MODELS / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.7, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(str(MODELS / "face_recognition_sface_2021dec.onnx"), "")
    vectors = [embedding(recognizer, detector, path) for path in args.image]
    master = normalize(np.mean(vectors, axis=0))
    store = EncryptedIdentityStore(args.database)
    store.enroll(args.name, [master] + vectors, replace=args.replace)
    print(f"Enrolled {args.name}: {len(vectors)} samples, 128-D, encrypted database")


if __name__ == "__main__":
    main()
