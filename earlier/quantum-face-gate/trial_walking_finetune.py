"""Fine-tune the pilot VQC on walking crops and compare on a separate clip."""
import csv
from collections import defaultdict
from pathlib import Path
import json
import shutil
import sys

import cv2
import numpy as np
import torch

from dynamic_quantum import suppress
from quantum_gate import QuantumGate, pixels, to_angles


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/walking-vqc-finetune"
PILOT = ROOT / "outputs/archive-vqc-pilot-20261118"
REVIEW = ROOT / "outputs/walking-vqc-review"
WALK = ROOT / "outputs/enrolled-person-tracking"


def windows(width, height):
    return np.array([(x, y, w, h)
                     for w in (48, 64, 80, 96, 112, 144, 176)
                     if (h := round(w * 1.4)) <= height and w <= width
                     for y in sorted(set(range(0, height - h + 1, h // 2)) | {height - h})
                     for x in sorted(set(range(0, width - w + 1, w // 2)) | {width - w})])


def overlaps(ref, boxes):
    intersection = np.maximum(np.minimum(np.add(ref[:2], ref[2:]), boxes[:, :2] + boxes[:, 2:])
                              - np.maximum(ref[:2], boxes[:, :2]), 0).prod(axis=1)
    return intersection / (ref[2] * ref[3] + boxes[:, 2:].prod(axis=1) - intersection)


def crop(frame, box):
    x, y, w, h = box
    return frame[y:y+h, x:x+w]


def frame_at(capture, index, shape):
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    if not ok:
        raise ValueError(f"Could not read frame {index}")
    return cv2.resize(frame, shape)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def encode(gate, crops):
    features = np.stack([pixels(img) for img in crops])
    return torch.from_numpy(to_angles(features, gate.mean, gate.components, gate.minimum, gate.maximum))


def training_set():
    selected = {int(row["frame"]) for row in read_csv(REVIEW / "frame_results.csv")}
    refs = defaultdict(list)
    for row in read_csv(WALK / "sightings.csv"):
        idx = round(float(row["source_seconds"]) * 25)
        if idx in selected and row["method"] == "face match":
            refs[idx].append(tuple(int(row[col]) for col in ("x", "y", "w", "h")))
    cap = cv2.VideoCapture(str(WALK / "walking.mp4"))
    boxes = windows(960, 540)
    positives = []
    try:
        for idx, face_boxes in sorted(refs.items()):
            frame = frame_at(cap, idx, (960, 540))
            for ref in face_boxes:
                scores = overlaps(ref, boxes)
                for position in np.argsort(scores)[-2:][::-1]:
                    if scores[position] >= 0.55:
                        positives.append(crop(frame, boxes[position]).copy())
    finally:
        cap.release()
    negatives = []
    for row in read_csv(REVIEW / "hard_negatives.csv"):
        img = cv2.imread(str(REVIEW / "candidate_negatives" / row["file"]))
        if img is None:
            raise ValueError(f"Unreadable reviewed crop {row['file']}")
        h, w = img.shape[:2]
        new_width = min(w, round(h / 1.4))
        left = (w - new_width) // 2
        negatives.extend((img, img[:, left:left+new_width]))
    assert positives and negatives
    return positives, negatives


def train(gate, positives, negatives):
    inputs = encode(gate, positives + negatives)
    labels = torch.tensor([1]*len(positives) + [0]*len(negatives))
    weights = torch.tensor([len(labels)/(2*len(negatives)),len(labels)/(2*len(positives))])
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(inputs, labels), batch_size=16,
                                       shuffle=True, generator=torch.Generator().manual_seed(42))
    optimizer = torch.optim.Adam(gate.model.parameters(), lr=0.003)
    losses = []
    gate.model.train()
    for epoch in range(6):
        total = 0
        for x, y in loader:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(gate.model(x), y, weight=weights)
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            total += loss.item()*len(x)
        losses.append(total/len(labels))
        print(f"Epoch {epoch+1} loss {losses[-1]:.4f}", flush=True)
    gate.model.eval()
    return losses


def score(model, encoded):
    with torch.inference_mode():
        return torch.cat([model(x).softmax(1)[:,1] for x in encoded.split(64)]).numpy()


def evaluate():
    sys.path.insert(0, str(ROOT / "classical-video-recognition/live"))
    from live_faces import DEFAULT_DETECTOR

    # YuNet is used offline as a reference annotator. It supplies no scan windows.
    detector = cv2.FaceDetectorYN_create(str(DEFAULT_DETECTOR), "", (960, 300), 0.7)
    source = ROOT / "classical-video-recognition/demo/two-person-input.mp4"
    capture = cv2.VideoCapture(str(source))
    base, tuned = QuantumGate(PILOT), QuantumGate(OUT / "model")
    proposals = windows(960, 300)
    threshold = float(base.metadata["threshold"])
    evaluations, panels = [], []
    try:
        for index, expected in ((10,1),(30,2),(50,1)):
            frame = frame_at(capture, index, (960, 300))
            _, found = detector.detect(frame)
            references = [tuple(int(v) for v in row[:4].round()) for row in found] if found is not None else []
            if len(references) != expected:
                raise ValueError(f"Reference detector disagrees with the known {expected}-face scene at frame {index}")
            columns = []
            encoded = encode(base, [crop(frame, b) for b in proposals])
            match = np.stack([overlaps(ref, proposals) for ref in references]) >= .5
            for name, gate in (("Original",base),("Fine-tuned",tuned)):
                scores = score(gate.model, encoded)
                accepted = suppress([tuple(proposal) for proposal in proposals], scores, threshold)
                accepted_boxes = np.array([b for b,_ in accepted]).reshape(-1,4)
                matches = np.stack([overlaps(ref, accepted_boxes) for ref in references]) >= .5
                result = dict(frame=index, model=name, expected=expected, proposed=int(match.any(axis=1).sum()),
                              matched=int(matches.any(axis=1).sum()), unmatched_boxes=int((~matches.any(axis=0)).sum()),
                              accepted=len(accepted))
                evaluations.append(result)
                annotated = frame.copy()
                for j,(x,y,w,h) in enumerate(accepted_boxes):
                    color = (60,225,60) if matches[:,j].any() else (90,150,245)
                    cv2.rectangle(annotated,(x,y),(x+w,y+h),color,1)
                for x,y,w,h in references:
                    cv2.rectangle(annotated,(x,y),(x+w,y+h),(255,175,50),2)
                banner = np.full((38,960,3), 34, np.uint8)
                cv2.putText(banner, f"{name}  |  {index/10:.0f}s  |  Matched {result['matched']}/{expected}  |  Unmatched boxes {result['unmatched_boxes']}",
                            (10,25),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),1)
                columns.append(np.vstack((banner, annotated)))
            panels.append(np.hstack(columns))
            print(f"Compared models at {index/10:g}s", flush=True)
    finally:
        capture.release()
    assert cv2.imwrite(str(OUT/"VQC_Walking_Finetune.png"), np.vstack(panels))
    return evaluations, len(proposals)


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    (OUT/"model").mkdir(parents=True,exist_ok=False)
    gate = QuantumGate(PILOT)
    positives, negatives = training_set()
    print(f"Training on {len(positives)} tracked face windows and {len(negatives)} negative windows",flush=True)
    losses = train(gate, positives, negatives)
    torch.save(gate.model.state_dict(), OUT/"model/weights.pt")
    shutil.copyfile(PILOT/"preprocess.npz",OUT/"model/preprocess.npz")
    tuned = {key: gate.metadata[key] for key in ("architecture","preprocess","threshold","simulator","labels")}
    tuned["training_note"] = "Walking-clip fine-tune. Threshold carried over for comparison."
    (OUT/"model/metadata.json").write_text(json.dumps(tuned,indent=2),encoding="utf-8")
    evaluations, proposals = evaluate()
    result = dict(positives=len(positives), negatives=len(negatives), reviewed_negatives=40, losses=losses,
                  evaluation=evaluations, proposals_per_frame=proposals, threshold=tuned["threshold"])
    (OUT/"results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
