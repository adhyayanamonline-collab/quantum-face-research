"""Create grouped face crops and proposed non-face crops from WIDER FACE annotations."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def annotations(path):
    with path.open(encoding="utf-8") as stream:
        while True:
            name = stream.readline().strip()
            if not name:
                break
            count = int(stream.readline())
            rows = []
            # Official zero-face records have one all-zero placeholder row.
            for _ in range(max(1, count)):
                values = [int(v) for v in stream.readline().split()]
                if len(values) < 10:
                    raise ValueError(f"Malformed annotation for {name}")
                rows.append(values)
            yield name, rows if count else []


def overlaps(box, faces):
    x, y, w, h = box
    # Exclude an additional 25% margin around every annotated face, even invalid ones.
    for fx, fy, fw, fh, *_ in faces:
        pad = max(fw, fh) * 0.25
        if x < fx+fw+pad and x+w > fx-pad and y < fy+fh+pad and y+h > fy-pad:
            return True
    return False


def prepare(args):
    if args.limit < 1:
        raise ValueError("Limit must be positive")
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")
    if not args.images.is_dir() or not args.annotations.is_file():
        raise ValueError("Images directory and annotation file must exist")
    for name in ("faces", "nonfaces"):
        (args.output / name).mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    counts = {"faces": 0, "nonfaces": 0}
    root = args.images.resolve()
    for relative, faces in annotations(args.annotations):
        image_path = (root / relative).resolve()
        if root not in image_path.parents:
            raise ValueError("Annotation path escapes the image directory")
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        group = hashlib.sha256(image.tobytes()).hexdigest()
        for index, row in enumerate(faces):
            x, y, w, h = row[:4]
            if row[7] != 0 or min(w, h) < 36 or row[8] == 2 or counts["faces"] >= args.limit:
                continue
            left, top, right, bottom = max(0, x), max(0, y), min(width, x+w), min(height, y+h)
            if min(right-left, bottom-top) < 36:
                continue
            target = args.output / "faces" / f"{group}__face{index}.jpg"
            if not cv2.imwrite(str(target), image[top:bottom, left:right]):
                raise ValueError(f"Cannot save {target}")
            counts["faces"] += 1
        # At most one background per source; all annotated boxes are exclusion zones.
        for _ in range(40):
            if counts["nonfaces"] >= args.limit or min(width, height) < 64:
                break
            size = int(rng.integers(48, min(256, width, height) + 1))
            x, y = int(rng.integers(0, width-size+1)), int(rng.integers(0, height-size+1))
            if overlaps((x, y, size, size), faces):
                continue
            target = args.output / "nonfaces" / f"{group}__background.jpg"
            if not cv2.imwrite(str(target), image[y:y+size, x:x+size]):
                raise ValueError(f"Cannot save {target}")
            counts["nonfaces"] += 1
            break
        if min(counts.values()) >= args.limit:
            break
    report = {"counts": counts, "review_required": True,
              "note": "Review nonfaces for unannotated human faces; remove contaminated crops before training.",
              "source_images": str(root), "annotations": str(args.annotations.resolve())}
    (args.output / "preparation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="WIDER_train/images")
    parser.add_argument("--annotations", type=Path, required=True, help="wider_face_train_bbx_gt.txt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1000, help="Maximum crops per class")
    args = parser.parse_args()
    try:
        prepare(args)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
