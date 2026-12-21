"""Run the trained street CNN + 10-qubit OpenCL classifier on a local video."""
import argparse
import csv
import json
import math
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def output_dir(parent, stem):
    parent.mkdir(parents=True, exist_ok=True)
    for index in range(1, 100000):
        target = parent / (stem if index == 1 else f"{stem}_{index}")
        try:
            target.mkdir()
            return target
        except FileExistsError:
            continue
    raise RuntimeError("Too many results with the same name")


def in_focus(crop64, strict=False):
    """Require both local contrast and high-frequency detail in the interior."""
    import cv2
    g = cv2.cvtColor(crop64, cv2.COLOR_BGR2GRAY)
    # Ignore the perimeter so a sharp background edge cannot dominate the test.
    center = (slice(9, -9), slice(9, -9))
    lap = float(cv2.Laplacian(g, cv2.CV_32F)[center].var())
    energy = sum(float((cv2.Sobel(g, cv2.CV_32F, x, 1-x)[center] ** 2).mean())
                 for x in (0, 1))
    # Require a little extra detail to resume a previously blurry track.
    return lap >= (150 if strict else 125) and 1000*lap/(energy+1) >= (21 if strict else 18)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Video file. Omit for a file picker.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs",
                        help="Parent directory for a new folder named after the video")
    parser.add_argument('--include-blurry', action='store_true',
                        help='Disable the default focus check for detections and optical flow')
    parser.add_argument('--include-partial', action='store_true',
                        help='Disable full-face filtering and allow optical-flow-only boxes')
    args = parser.parse_args()
    if args.input is None:
        import tkinter as tk
        from tkinter.filedialog import askopenfilename
        root = tk.Tk()
        root.withdraw()
        name = askopenfilename(title="Choose a video for the 10-qubit model")
        root.destroy()
        if not name:
            return
        args.input = Path(name)
    src = args.input.resolve()
    if not src.is_file():
        parser.error(f"Video not found: {src}")
    print("Loading street model for", src, flush=True)
    from street_model import load, infer, cv2, np
    from tracking_10q import MotionDetector, match
    from imageio_ffmpeg import get_ffmpeg_exe

    cap = cv2.VideoCapture(str(src))
    ok, frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not ok or not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Cannot read video or determine frame rate")
    height, width = frame.shape[:2]
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    scale = 640 / max(width, height)
    size = tuple(max(16, round(v * scale)) for v in (width, height))
    factor = np.array([width / size[0], height / size[1]] * 2)
    detector = MotionDetector(ROOT / 'models_10q/face_detection_yunet_2023mar.onnx', size, 14)
    model = load()
    if not args.include_partial:
        from full_face import geometry, load_visibility, visible_scores
        visibility = load_visibility()
        print('Full-face mode: current landmarks and visibility required', flush=True)
    folder = output_dir(args.output_dir.resolve(), src.stem)
    print(f"{width}x{height} at {fps:.4f} fps -> {folder}", flush=True)
    tmp = folder / 'encoding.mp4'
    ff = get_ffmpeg_exe()
    enc = subprocess.Popen([ff, '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
        '-s', f'{width}x{height}', '-r', str(fps), '-i', 'pipe:0', '-an',
        '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-preset', 'veryfast',
        '-crf', '21', '-pix_fmt', 'yuv420p', str(tmp)], stdin=subprocess.PIPE)
    tracks = []
    skipped = flow_skipped = partial_skipped = 0
    i = accepted = total = flow = seq = 0
    start = report = time.monotonic()
    try:
        with (folder / 'detections.csv').open('w', newline='') as d, (folder / 'frames.csv').open('w', newline='') as f:
            dw, fw = csv.writer(d), csv.writer(f)
            dw.writerow(['frame', 'seconds', 'track', 'x', 'y', 'width', 'height', 'decision', 'smoothed_score'])
            fw.writerow(['frame', 'seconds', 'yunet', 'accepted', 'rejected', 'flow_only', 'blur_skipped', 'flow_blur_skipped', 'partial_skipped'])
            while ok:
                now = i / fps
                small = cv2.resize(frame, size)
                detector.advance(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), tracks, now)
                boxes = detector.detect(small)
                found = match(tracks, boxes, now)
                # match() returns detections in stable descending size order.
                ordered = sorted(zip(boxes, detector.last_rows), key=lambda pair: -pair[0][2])
                current = {t: row for t, (_, row) in zip(found, ordered)}
                projected = [t for t in tracks if t not in found and t.flow and t.face]
                if not args.include_partial:
                    # No fresh landmarks means there is no current visibility evidence.
                    projected = []
                    for t in tracks:
                        if t not in current:
                            t.face = t.raw = t.score = None
                candidates, crops, active, bridging = [], [], [], []
                partial = 0
                # Check unannotated pixels in this frame, even for projected boxes.
                for t in found + projected:
                    if not hasattr(t, 'num'):
                        seq += 1
                        t.num = seq
                    x, y, w, h = np.rint(t.box * factor).astype(int)
                    c = cv2.resize(frame[y:y+h, x:x+w], (64, 64), interpolation=cv2.INTER_AREA)
                    if not args.include_blurry and not in_focus(c, getattr(t, 'blurred', False)):
                        t.blurred = True
                        t.face = t.raw = t.score = None
                        continue
                    t.blurred = False
                    if t in projected:
                        bridging.append(t)
                    elif not args.include_partial and not geometry(current[t], size):
                        partial += 1
                        t.face = t.raw = t.score = None
                    else:
                        candidates.append((t, c))
                if candidates:
                    visibility_scores = ([1.] * len(candidates) if args.include_partial else
                                         visible_scores(visibility, [c for _, c in candidates]))
                    for (t, c), confidence in zip(candidates, visibility_scores):
                        if not np.isfinite(confidence) or confidence < .75:
                            partial += 1
                            t.face = t.raw = t.score = None
                            continue
                        active.append(t)
                        crops.extend([c, c[3:-3, 3:-3], cv2.flip(c, 1)])
                if crops:
                    scores = infer(model, crops).reshape(-1, 3)
                    for t, s in zip(active, scores):
                        t.update(float(s[0]), float(s.mean()))
                missed = len(found) - len(active) - partial
                partial_skipped += partial
                missed_flow = len(projected) - len(bridging)
                skipped += missed
                flow_skipped += missed_flow
                for t in active + bridging:
                    x, y, w, h = np.rint(t.box * factor).astype(int)
                    if t in bridging:
                        decision, score, color = 'Flow', '', (240, 210, 130)
                    else:
                        decision = 'Face' if t.face else 'Reject'
                        score = round(t.score, 6)
                        color = (95, 245, 95) if t.face else (30, 160, 255)
                    dw.writerow([i, round(now, 6), t.num, x, y, w, h, decision, score])
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    label = decision if score == '' else f'{decision} {score:.0%}'
                    for ink, thick in [((0, 0, 0), 3), (color, 1)]:
                        cv2.putText(frame, label, (max(0, min(width-116, x)), max(17, y-4)),
                                    0, .5, ink, thick, cv2.LINE_AA)
                yes = sum(int(t.face) for t in active)
                fw.writerow([i, round(now, 6), len(found), yes, len(active)-yes, len(bridging), missed, missed_flow, partial])
                total += len(active)
                accepted += yes
                flow += len(bridging)
                cv2.rectangle(frame, (0, 0), (370, 29), (24, 22, 19), -1)
                cv2.putText(frame, (f'In focus {len(active)}  |  10Q {yes}  |  Flow {len(bridging)}' if args.include_partial
                             else f'Full face candidates {len(active)}  |  10Q {yes}'),
                            (8, 20), 0, .54, (255, 255, 255), 1, cv2.LINE_AA)
                enc.stdin.write(memoryview(frame))
                i += 1
                if time.monotonic() - report > 5:
                    report = time.monotonic()
                    print(f'{i}/{expected} frames, {i/(report-start):.1f} fps, {accepted}/{total} accepted', flush=True)
                    f.flush()
                    d.flush()
                ok, frame = cap.read()
    finally:
        cap.release()
        try:
            enc.stdin.close()
        finally:
            status = enc.wait()
    if status:
        raise RuntimeError(f'Video encoder exited with status {status}')
    final = folder / 'detected.mp4'
    subprocess.run([ff, '-v', 'error', '-n', '-i', str(tmp), '-i', str(src),
                    '-map', '0:v:0', '-map', '1:a:0?', '-c:v', 'copy', '-c:a', 'aac',
                    '-t', str(i/fps), str(final)], check=True)
    check = cv2.VideoCapture(str(final))
    count = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
    check.release()
    if count != i:
        raise RuntimeError(f'Export contains {count} frames, expected {i}')
    tmp.unlink()
    result = dict(source=str(src), model='street10.pth', gpu=model.qlayer.gpu.device.name,
                  frames=i, reported_source_frames=expected, fps=fps, seconds=i/fps,
                  full_face_only=not args.include_partial, partial_skipped=partial_skipped,
                  candidates=total+skipped+partial_skipped, classified=total, blur_skipped=skipped,
                  flow_blur_skipped=flow_skipped, blur_filter=not args.include_blurry, accepted=accepted, rejected=total-accepted, flow_only=flow)
    if expected > 0 and i != expected:
        result['warning'] = 'Decoded frame count differs from metadata. Check source for damage.'
        print(result['warning'])
    (folder / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(result)
    print('Saved', final)


if __name__ == '__main__':
    main()
