"""Quantum crop classification, YuNet face gating, and optional FaceNet recognition."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from quantum_gate import QuantumGate

LIVE = Path(__file__).resolve().parents[1] / "classical-video-recognition" / "live"
sys.path.insert(0, str(LIVE))
from live_faces import (DEFAULT_DETECTOR, DEFAULT_GALLERY, DEFAULT_WEIGHTS, FaceEngine,
                        Gallery, LiveFrames, display, match_identity)


class LiveFaceTracker:
    """Assign short-lived display numbers to spatial face tracks."""

    def __init__(self):
        from person_tracker import PersonTracker

        self.tracker = PersonTracker(max_gap=12)
        self.numbers = {}

    def reset(self):
        self.tracker.active.clear()
        self.numbers.clear()

    def labels(self, candidates, frame_number):
        ordered = sorted(candidates, key=lambda item: item[0][:2])
        detections = [((left, top, right-left, bottom-top), candidate["face_probability"])
                      for (left, top, right, bottom), candidate in ordered]
        tracks = self.tracker.update(detections, frame_number)
        self.numbers = {track: number for track, number in self.numbers.items() if track in self.tracker.active}
        reserved = set(self.numbers.values())
        for (bounds, candidate), track in zip(ordered, tracks, strict=True):
            if not candidate["accepted"]:
                continue
            if track not in self.numbers:
                number = next(number for number in range(1, len(reserved) + 2) if number not in reserved)
                self.numbers[track] = number
                reserved.add(number)
            candidate["person_number"] = self.numbers[track]
            yield bounds, candidate["name"] or f"Person {self.numbers[track]}", True


def process(frame, gate, detector, engine=None, people=(), threshold=0.5, *,
            tracker=None, frame_number=None):
    started = time.perf_counter()
    if engine is not None:
        frame, boxes = engine.detect(frame)
    else:
        detector.setInputSize((frame.shape[1], frame.shape[0]))
        _, boxes = detector.detect(frame)
        boxes = [] if boxes is None else boxes
    crops = []
    valid = []
    for face in boxes:
        x, y, w, h = face[:4].round().astype(int)
        left, top = max(0, x), max(0, y)
        right, bottom = min(frame.shape[1], x+w), min(frame.shape[0], y+h)
        if right <= left or bottom <= top:
            continue
        crops.append(frame[top:bottom, left:right])
        valid.append((face, (left, top, right, bottom)))
    probabilities = (gate.probabilities(crops) if tracker is not None
                     else [gate.probability(crop) for crop in crops])

    results = []
    for (face, bounds), probability in zip(valid, probabilities, strict=True):
        probability = float(probability)
        accepted = probability >= threshold
        name, score = None, None
        if accepted and engine is not None:
            aligned = engine.align(frame, face)
            if aligned is not None:
                name, score = match_identity(engine.embed([aligned])[0], people, 0.65, 0.15)
        results.append({"box": [int(v) for v in face[:4]], "face_probability": probability,
                        "accepted": accepted, "name": name, "cosine": None if score is None else float(score)})

    annotated = frame.copy()
    if tracker is None:
        labels = []
        for (_, bounds), candidate in zip(valid, results, strict=True):
            accepted = candidate["accepted"]
            label = (candidate["name"] or ("Unknown" if engine else "Face")) if accepted else "Rejected"
            labels.append((bounds, f"{label} Q={candidate['face_probability']:.2f}", accepted))
    else:
        candidates = [(bounds, candidate) for (_, bounds), candidate in zip(valid, results, strict=True)]
        labels = tracker.labels(candidates, frame_number)

    label_min_y = 18 if tracker is None else 48
    for (left, top, right, bottom), label, accepted in labels:
        color = (0, 200, 0) if accepted else (0, 0, 220)
        cv2.rectangle(annotated, (left, top), (right, bottom), color, 2)
        cv2.putText(annotated, label, (left, max(label_min_y, top-7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return annotated, {"candidates": results, "processing_ms": (time.perf_counter()-started)*1000}


def run_continuous(source, gate, detector, engine, people, threshold):
    tracker = LiveFaceTracker()
    sequence, generation, analyzed = 0, None, 0
    waiting = np.zeros((400, 640, 3), np.uint8)
    preview = waiting
    print("Continuous quantum face detection | Q quit", flush=True)
    with LiveFrames(source) as camera:
        while True:
            frame, sequence, current_generation = camera.next(sequence)
            if current_generation != generation:
                tracker.reset()
                generation = current_generation
                preview = waiting
            if frame is not None:
                analyzed += 1
                preview, result = process(frame, gate, detector, engine, people, threshold,
                                          tracker=tracker, frame_number=analyzed)
                if analyzed == 1 or analyzed % 120 == 0:
                    active = sorted(item["person_number"] for item in result["candidates"] if item["accepted"])
                    print(json.dumps({"frames": analyzed, "width": frame.shape[1], "height": frame.shape[0],
                                      "person_numbers": active, "processing_ms": result["processing_ms"]}), flush=True)
            instruction = "Waiting for camera | Q quit" if preview is waiting else "Q quit"
            if display(preview.copy(), instruction, delay=1, title="8-qubit VQC | Continuous Face Detection") in (27, ord("q")):
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--patch", type=Path, help="Classify an already cropped image without YuNet")
    source.add_argument("--camera", type=int)
    source.add_argument("--oak", action="store_true")
    parser.add_argument("--output", type=Path, help="New annotated image; required for --image")
    parser.add_argument("--continuous", action="store_true", help="Continuously classify and track faces in the camera preview")
    parser.add_argument("--recognize", action="store_true", help="Use existing FaceNet and gallery after the gate")
    parser.add_argument("--gallery", type=Path, default=DEFAULT_GALLERY)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--threshold", type=float, default=0.5, help="Uncalibrated face-classification threshold")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1 or args.width < 320:
        parser.error("Use threshold in [0,1] and width >= 320")
    if (args.image is not None) != (args.output is not None):
        parser.error("Use --output with --image only")
    if args.continuous and args.camera is None and not args.oak:
        parser.error("Use --continuous with --camera or --oak")
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    gallery = None
    try:
        gate = QuantumGate(args.bundle)
        if args.patch:
            probability = gate.probability(cv2.imread(str(args.patch)))
            print(json.dumps({"face_probability": probability, "label": "Face" if probability >= args.threshold else "Non-face"}))
            return
        engine, people = None, ()
        if args.recognize:
            if not args.gallery.is_file():
                raise ValueError(f"Gallery does not exist: {args.gallery}")
            engine = FaceEngine(args)
            gallery = Gallery(args.gallery, engine.profile)
            people = gallery.samples()
        if not args.detector.is_file():
            raise ValueError(f"YuNet model does not exist: {args.detector}")
        detector = cv2.FaceDetectorYN_create(str(args.detector), "", (320, 320), 0.7)
        if args.image:
            frame = cv2.imread(str(args.image))
            if frame is None:
                raise ValueError(f"Cannot read image: {args.image}")
            annotated, result = process(frame, gate, detector, engine, people, args.threshold)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(args.output), annotated):
                raise ValueError("Failed to save annotated image")
            print(json.dumps(result, indent=2))
        elif args.continuous:
            run_continuous("oak" if args.oak else args.camera, gate, detector, engine, people, args.threshold)
        else:
            print("Quantum simulator enabled. C capture | L preview | Q quit", flush=True)
            frozen, sequence = None, 0
            with LiveFrames("oak" if args.oak else args.camera) as camera:
                while True:
                    if frozen is None:
                        frame, sequence, _ = camera.next(sequence)
                        preview = frame.copy() if frame is not None else np.zeros((400, 640, 3), np.uint8)
                    else:
                        preview = frozen.copy()
                    key = display(preview, "C capture | L preview | Q quit", delay=25,
                                  title="8-qubit VQC | FaceNet Recognition" if engine else "8-qubit VQC | Face Detection")
                    if key in (27, ord("q")):
                        break
                    if key == ord("l"):
                        frozen = None
                    if key == ord("c") and frozen is None and frame is not None:
                        frozen, result = process(frame, gate, detector, engine, people, args.threshold)
                        print(json.dumps(result), flush=True)
    except (ValueError, OSError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    finally:
        if gallery is not None:
            gallery.db.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
