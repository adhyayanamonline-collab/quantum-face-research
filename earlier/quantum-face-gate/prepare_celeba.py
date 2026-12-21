"""CelebA face crops plus annotation-excluded backgrounds; no learned face detector."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

from prepare_wider import annotations, overlaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--celeba", type=Path, required=True, help="Aligned CelebA ID_image.jpg files")
    parser.add_argument("--background-zip", type=Path, required=True, help="WIDER_train.zip; background only")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    args = parser.parse_args()
    if args.output.exists() or args.count < 16:
        parser.error("Use a new output directory and at least 16 samples per class")
    for folder in ("faces", "nonfaces"):
        (args.output / folder).mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    faces = sorted(args.celeba.glob("*.jpg"))
    rng.shuffle(faces)
    manifest, counts, identities = [], {"faces": 0, "nonfaces": 0}, {}
    for path in faces:
        if "_" not in path.stem:
            raise ValueError("Expected ID_image.jpg filenames to preserve identity groups")
        identity = path.stem.split("_")[0]
        if identities.get(identity, 0) >= 3:
            continue
        image = cv2.imread(str(path))
        if image is None:
            continue
        height, width = image.shape[:2]
        size = int(min(width, height)*0.85)
        x, y = (width-size)//2, (height-size)//2
        group = f"celeba-id{identity}"
        target = args.output / "faces" / f"{group}__{path.stem}.jpg"
        if not cv2.imwrite(str(target), image[y:y+size, x:x+size]):
            raise RuntimeError(f"Cannot save {target}")
        manifest.append({"source": str(path), "crop": str(target), "group": group, "class": 1})
        identities[identity] = identities.get(identity, 0)+1
        counts["faces"] += 1
        if counts["faces"] >= args.count:
            break
    entries = list(annotations(args.annotations))
    rng.shuffle(entries)
    with zipfile.ZipFile(args.background_zip) as archive:
        for relative, boxes in entries:
            encoded = archive.read("WIDER_train/images/"+relative)
            image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            height, width = image.shape[:2]
            if min(height, width) < 48:
                continue
            for _ in range(60):
                size = int(rng.integers(36, min(width, height, 256)+1))
                x, y = int(rng.integers(0, width-size+1)), int(rng.integers(0, height-size+1))
                if overlaps((x, y, size, size), boxes):
                    continue
                group = "background-"+hashlib.sha256(encoded).hexdigest()
                target = args.output / "nonfaces" / f"{group}__crop.jpg"
                if not cv2.imwrite(str(target), image[y:y+size, x:x+size]):
                    raise RuntimeError(f"Cannot save {target}")
                manifest.append({"source": relative, "crop": str(target), "group": group,
                                 "class": 0, "box": [x, y, size, size]})
                counts["nonfaces"] += 1
                break
            if counts["nonfaces"] >= args.count:
                break
    if min(counts.values()) < args.count:
        raise ValueError(f"Insufficient samples: {counts}")
    report = {"counts": counts, "celeba_identities": len(identities), "manifest": manifest,
              "face_source": "Aligned CelebA; fixed central crop, no YuNet/Haar",
              "negative_source": "WIDER training backgrounds outside every annotated face plus margin",
              "limitations": "Generated negative labels may miss unannotated faces. Not independently reviewed. No identity registration."}
    (args.output / "preparation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"counts": counts, "celeba_identities": len(identities)}), flush=True)


if __name__ == "__main__":
    main()
