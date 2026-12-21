"""Check source syntax, model integrity and stored decisions without a GPU or face data."""
import csv
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V5 = ROOT / "FullFrame_10Q_V5"
C5 = ROOT / "FullFrame_10Q_V5_C" / "validation"
C6 = ROOT / "FullFrame_10Q_V6_C" / "validation"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(ok, label):
    if not ok:
        raise ValueError(label)


def main():
    weights = (ROOT / "weights.sha256").read_text().splitlines()
    for line in weights:
        digest, name = line.split("  ", 1)
        require(sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    print(f"Verified {len(weights)} model files")
    sources = 0
    for path in ROOT.rglob("*.py"):
        if set(path.relative_to(ROOT).parts) & {".venv", "venv", "deps", "build", ".git"}:
            continue
        compile(path.read_bytes(), str(path), "exec")
        sources += 1
    print(f"Compiled {sources} Python sources in memory")

    cutoff = load(V5 / "calibration.json")["cut"]
    report = load(V5 / "test.json")
    require(report["cut"] == cutoff == 0.90, "V5 calibration")
    require([sum(row) for row in report["confusion"]] == [192, 460, 1573], "test split")
    require(report["accepted"] == [0, 13, 598], "crop results")
    summary = list(csv.DictReader((C6 / "streets.csv").read_text(encoding="utf-8-sig").splitlines()))
    total = kept = new = passed = 0
    for city in ["New_Delhi", "Bangalore", "Sydney"]:
        reference = load(V5 / "results" / (city + "_gate.json"))
        v5 = load(C5 / (city + ".json"))
        compatibility = load(C6 / (city + "-V5.json"))
        v6 = load(C6 / (city + "-V6.json"))
        for frames in (reference, v5, compatibility, v6):
            require(len(frames) == 120, city + " length")
            for frame in frames:
                for box in frame:
                    scores = box["scores"]
                    require(len(scores) == 3 and abs(sum(scores) - 1) < 1e-5, city + " scores")
                    label = ["non-face", "partial", "full"][scores.index(max(scores))]
                    require(box["label"] == label, city + " label")
                    require(box["accepted"] == (label == "full" and scores[2] >= cutoff), city + " gate")
        for other in (v5, compatibility):
            for left, right in zip(reference, other):
                require(len(left) == len(right), city + " proposal count")
                for a, b in zip(left, right):
                    require(all(a[k] == b[k] for k in ("box", "label", "accepted")), city + " parity")
                    require(max(abs(x-y) for x, y in zip(a["scores"], b["scores"])) < 1e-5, city + " tolerance")
        for version, frames in (("V5", v5), ("V6", v6)):
            rows = [r for r in summary if r["city"] == city and r["mode"] == version]
            boxes = [b for frame in frames for b in frame]
            accepts = sum(b["accepted"] for b in boxes)
            require(len(rows) == 1 and int(rows[0]["boxes"]) == len(boxes)
                    and int(rows[0]["accepted"]) == accepts, city + " summary")
            if version == "V5":
                total += len(boxes)
                kept += accepts
            else:
                new += len(boxes)
                passed += accepts
    require((total, kept, new, passed) == (227, 45, 198, 78), "street totals")
    print(f"360 archived frames verified. V5 accepted {kept}/{total}, V6 accepted {passed}/{new}.")
    print("These are saved trace checks. No new model inference was performed.")


if __name__ == "__main__":
    main()
