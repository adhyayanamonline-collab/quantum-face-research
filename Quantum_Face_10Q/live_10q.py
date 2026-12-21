"""Local webcam preview. Only aggregate runtime statistics are logged."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import time
import cv2
import joblib
import numpy as np
import pyopencl as cl
import torch
from tracking_10q import match, MotionDetector
from gpu10 import OpenCLLayer
from train_face_10q import VQC, OUTPUT, enhance_image, face_cascade, ROI_SIZE, apply_angles

TITLE = "10-qubit face test | OpenCL GPU"


def open_camera():
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        cap = cv2.VideoCapture(0, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            ok, frame = cap.read()
            if ok:
                print(cap.getBackendName(), frame.shape)
                return cap, frame
        cap.release()
    raise RuntimeError("Cannot read webcam 0. Check camera permission and other camera apps.")


@torch.no_grad()
def make_predictor():
    cv2.setNumThreads(2)
    torch.set_num_threads(1)
    model = VQC()
    model.qlayer = OpenCLLayer(model.qlayer.weights)
    path = OUTPUT / "vqc_face_model_roi_10q.pth"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    transform = joblib.load(OUTPUT / "pca_detection_roi_10q.pkl")
    print("Loaded", path)
    gpu = model.qlayer.gpu
    gpu.q = cl.CommandQueue(gpu.ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    kernel = gpu.f
    events = []

    def timed_kernel(*args):
        event = kernel(*args)
        events.append(event)
        return event

    gpu.f = timed_kernel

    def predict(crops):
        events.clear()
        pixels = np.stack([cv2.resize(c, ROI_SIZE, interpolation=cv2.INTER_AREA).ravel()
                           for c in crops]).astype(np.float32) / 255
        angles = torch.from_numpy(np.ascontiguousarray(apply_angles(pixels, transform), np.float32))
        scores = torch.cat([model(batch) for batch in angles.split(32)]).softmax(1)[:, 1].numpy()
        if not np.isfinite(scores).all():
            raise RuntimeError("Non-finite model output")
        ms = sum(e.profile.end - e.profile.start for e in events) / 1e6
        return scores, ms

    return predict


@torch.no_grad()
def main():
    predict = make_predictor()
    detector = MotionDetector(OUTPUT / 'face_detection_yunet_2023mar.onnx')
    import sys
    compare = '--compare' in sys.argv
    both = haar_only = yunet_only = neither = flow_frames = moving = moving_extra = 0
    prev_box = None
    cap, frame = open_camera()
    try:
        cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
        frames = candidates = accepted = batches = 0
        total_ms = fps = 0.
        last = time.perf_counter()
        tracks = []
        raw_flips = stable_flips = raw_yes = missing = comparisons = 0
        previous = 0
        while True:
            gray = enhance_image(frame)
            now = time.perf_counter()
            detector.advance(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY), tracks, now)
            boxes = detector.detect(frame)
            current = np.array(max(boxes,key=lambda b:b[2])) if boxes else None
            if compare and both+yunet_only < 300:
                haar = any(b[2]>=60 for b in face_cascade.detectMultiScale(gray,1.1,5,minSize=(30,30)))
                both += int(haar and bool(boxes))
                haar_only += int(haar and not boxes)
                yunet_only += int(not haar and bool(boxes))
                neither += int(not haar and not boxes)
                if current is not None and prev_box is not None:
                    diff = current-prev_box
                    if np.linalg.norm(diff[:2]+diff[2:]/2) >= 5:
                        moving += 1
                        moving_extra += int(not haar)
            prev_box = current
            active = match(tracks, boxes, now)
            bridging = [t for t in tracks if t not in active and t.face and t.flow]
            flow_frames += int(bool(bridging) and not active)
            missing += int(not active)
            crops = []
            for box, track in zip(sorted(boxes, key=lambda b: -b[2]), active):
                x,y,w,h = box
                crops.append(gray[y:y+h,x:x+w])  # unchanged baseline
                x,y,w,h = np.rint(track.box).astype(int)
                crop = gray[y:y+h,x:x+w]
                d = max(1,round(.05*w))
                crops.extend([crop, crop[d:-d,d:-d], cv2.flip(crop,1)])
            if not frames and not crops:
                h,w = gray.shape
                _, ms = predict([gray[h//4:3*h//4, w//2-h//4:w//2+h//4]])
                print(f"Camera center crop warmup only, kernel={ms:.4f} ms")
            view = cv2.flip(frame, 1)
            if crops:
                scores, ms = predict(crops)
                total_ms += ms
                batches += 1
                candidates += len(active)
                for track, values in zip(active, scores.reshape(-1,4)):
                    comparisons += int(track.raw is not None)
                    r, f = track.update(values[0], float(values[1:].mean()))
                    raw_flips += r
                    stable_flips += f
                    raw_yes += int(track.raw)
                    accepted += int(track.face)
                    score = track.score
                    x,y,w,h = np.rint(track.box).astype(int)
                    x = view.shape[1] - x - w
                    color = (110,245,105) if track.face else (50,175,255)
                    label = "Face" if track.face else "Rejected"
                    cv2.rectangle(view, (x,y), (x+w,y+h), color, 2)
                    cv2.putText(view, f"{label} | smoothed {score:.0%}",
                                (max(0,min(x,view.shape[1]-245)),max(22,y-7)),
                                cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)
            for track in tracks:
                if track in bridging:
                    x,y,w,h = np.rint(track.box).astype(int)
                    x = view.shape[1]-x-w
                    cv2.rectangle(view,(x,y),(x+w,y+h),(190,190,190),1)
                    cv2.putText(view,"Optical flow",(x,max(y-6,20)),cv2.FONT_HERSHEY_SIMPLEX,.55,(210,210,210),1)
            frames += 1
            now = time.perf_counter()
            if now-last >= 2 or frames == 1:
                fps = (frames-previous)/(now-last) if frames > 1 else 0
                print(f"frames={frames} fps={fps:.1f} candidates={candidates} accepted={accepted} "
                      f"missing={missing} raw_yes={raw_yes} pairs={comparisons} raw_flips={raw_flips} stable_flips={stable_flips} "
                      f"both={both} haar_only={haar_only} yunet_only={yunet_only} neither={neither} flow={flow_frames} moving={moving} moving_extra={moving_extra} "
                      f"gpu_batches={batches} avg_kernel_ms={total_ms/max(batches,1):.4f}", flush=True)
                previous, last = frames, now
            status = f"{ms:.2f} ms GPU" if crops else ("Tracking" if bridging else "No candidate")
            cv2.rectangle(view, (0,len(view)-32), (view.shape[1],len(view)), (24,22,20), -1)
            cv2.putText(view, f"10Q OpenCL  |  {fps:.1f} FPS  |  {status}  |  Q / Esc quit",
                        (10,len(view)-10), cv2.FONT_HERSHEY_SIMPLEX,.54,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(TITLE, view)
            if cv2.waitKey(1) & 255 in (27,81,113) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)<1:
                break
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Webcam disconnected")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Camera released")


if __name__ == "__main__":
    main()
