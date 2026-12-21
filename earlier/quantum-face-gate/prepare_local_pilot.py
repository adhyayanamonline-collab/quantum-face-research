"""Small real-image smoke dataset, using existing faces and reviewed background images."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faces", type=Path, required=True)
    parser.add_argument("--backgrounds", type=Path, nargs="+", required=True,
                        help="Manually reviewed images with no human faces")
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=80)
    args = parser.parse_args()
    if args.count < 8 or len(args.backgrounds) < 4:
        parser.error("Use at least 8 samples per class and 4 independent background images")
    if args.output.exists():
        parser.error("Output already exists")
    for folder in ("faces", "nonfaces"):
        (args.output / folder).mkdir(parents=True, exist_ok=False)
    detector = cv2.FaceDetectorYN_create(str(args.detector), "", (320, 320), 0.8)
    counts = {"faces": 0, "nonfaces": 0}
    manifest = []
    for path in sorted(args.faces.glob("*.jpg")):
        image = cv2.imread(str(path))
        if image is None:
            continue
        detector.setInputSize((image.shape[1], image.shape[0]))
        _, boxes = detector.detect(image)
        if boxes is None or len(boxes) != 1:
            continue
        x, y, w, h = boxes[0, :4].round().astype(int)
        left, top, right, bottom = max(0, x), max(0, y), min(image.shape[1], x+w), min(image.shape[0], y+h)
        if min(right-left, bottom-top) < 36:
            continue
        group = hashlib.sha256(image.tobytes()).hexdigest()
        target = args.output / "faces" / f"{group}__face.jpg"
        if not cv2.imwrite(str(target), image[top:bottom, left:right]):
            raise RuntimeError(f"Cannot save {target}")
        manifest.append({"source": str(path), "crop": target.name, "class": 1})
        counts["faces"] += 1
        if counts["faces"] >= args.count:
            break
    rng = np.random.default_rng(42)
    for index in range(args.count):
        path = args.backgrounds[index % len(args.backgrounds)]
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read background: {path}")
        height, width = image.shape[:2]
        size = int(rng.integers(max(8, min(height, width)//4), min(height, width)+1))
        x, y = int(rng.integers(0, width-size+1)), int(rng.integers(0, height-size+1))
        group = hashlib.sha256(image.tobytes()).hexdigest()
        target = args.output / "nonfaces" / f"{group}__crop{index}.jpg"
        if not cv2.imwrite(str(target), image[y:y+size, x:x+size]):
            raise RuntimeError(f"Cannot save {target}")
        counts["nonfaces"] += 1
        manifest.append({"source": str(path), "crop": target.name, "class": 0})
    report = {"counts": counts, "purpose": "Small workflow pilot only; not a research benchmark",
              "face_labels": "YuNet-selected CelebA crops; not independently annotated",
              "backgrounds": "Human-reviewed source images; crops grouped by source",
              "manifest": manifest}
    (args.output / "preparation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
