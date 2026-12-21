"""Shared laptop V5 face pipeline and local identity templates."""
from pathlib import Path
import argparse
import json
import os
import cv2 as cv
import numpy as np
from v5 import Cascade, cutouts, preview, threshold_value, views

ROOT = Path(__file__).resolve().parent
GALLERY = ROOT / "gallery" / "people.json"
DEFAULT_SIMILARITY = 0.55
MARGIN = 0.05
SAMPLES = 8


def unit(vector):
    x = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(x)
    if x.shape != (128,) or not np.isfinite(norm) or norm < 1e-6:
        raise ValueError("Invalid face embedding")
    return x / norm


def load_people(path=GALLERY):
    if not path.exists():
        return {}
    return {name: unit(x) for name, x in json.loads(path.read_text(encoding="utf8")).items()}


def save_person(name, samples, path=GALLERY):
    if len(samples) != SAMPLES:
        raise ValueError("Registration incomplete")
    people = load_people(path)
    if name.casefold() in {n.casefold() for n in people}:
        raise ValueError("Name already registered. Choose a different name.")
    people[name] = unit(np.mean(samples, axis=0))
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({k: v.tolist() for k,v in people.items()}), encoding="utf8")
    os.replace(temp, path)


def match(vector, people, threshold=DEFAULT_SIMILARITY):
    if not people:
        return "Unknown", None
    scores = sorted(((float(np.clip(vector @ ref, -1, 1)), name)
                     for name, ref in people.items()), reverse=True)
    score, name = scores[0]
    if score < threshold or (len(scores)>1 and score-scores[1][0] < MARGIN):
        return "Unknown", score
    return name, score


def embedding(encoder, frame, rect):
    # Use original pixels around the mask, keeping eyes and jaw in the crop.
    x,y,r,b = rect
    w,h = r-x+1,b-y+1
    if min(w,h) < 48:
        return None
    side = max(w*1.40,h*1.20)
    scale = 112/side
    matrix = np.float32([[scale,0,56-(x+r)*.5*scale],
                         [0,scale,70-(y+b)*.5*scale]])
    crop = cv.warpAffine(frame, matrix, (112,112), borderMode=cv.BORDER_REPLICATE)
    return unit(encoder.feature(crop).reshape(-1))


class Pipeline:
    def __init__(self):
        os.chdir(ROOT)  # V5 loads its weights and calibration relative to this folder.
        self.net = Cascade()
        self.cut = threshold_value()
        self.encoder = cv.FaceRecognizerSF.create(str(ROOT/"face_recognition_sface_2021dec.onnx"), "")
        print("Identity: SFace CPU / cosine similarity", flush=True)

    def process(self, frame, width, boxes=True, mode=0):
        self.net.predict(frame, width, self.cut)
        bounds = {}
        prob, faces = cutouts(frame, self.net, bounds)
        display = preview(frame, faces, views(frame, prob, .5)[::2] if mode else (),
                          mode, self.net, boxes, bounds)
        found = [(rect, embedding(self.encoder, frame, rect)) for rect in bounds.values()]
        return display, found


def label(display, rect, text, color=(235,235,235)):
    size = cv.getTextSize(text,cv.FONT_HERSHEY_SIMPLEX,.54,1)[0][0]
    x = max(0,min(rect[0],display.shape[1]-size-12))
    y = max(0,rect[1]-26)
    cv.rectangle(display,(x,y),(x+size+12,y+24),(22,22,22),-1)
    cv.putText(display,text,(x+6,y+17),cv.FONT_HERSHEY_SIMPLEX,.54,color,1,cv.LINE_AA)


def options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, choices=(128,160,192,256,320))
    parser.add_argument("--frames", type=int, default=0, help="Optional preview frame limit")
    return parser


def stream(args, title, pipeline, callback):
    video = getattr(args,"video",None)
    cap = None
    mode,boxes,n = 0,True,0
    width = args.width or (256 if video else 128)
    try:
        if video:
            cap = cv.VideoCapture(str(video))
            ok,img = cap.read()
            if not ok:
                raise RuntimeError("Cannot open video")
        else:
            for backend in (cv.CAP_DSHOW,cv.CAP_MSMF):
                cap = cv.VideoCapture(args.camera, backend)
                cap.set(3,640)
                cap.set(4,480)
                ok,img = cap.read()
                if ok:
                    break
                cap.release()
            if not ok:
                raise RuntimeError("Camera unavailable. Close other camera apps or try --camera 1.")
        while ok:
            if video:
                scale = min(1.,960/max(img.shape[:2]))
                frame = cv.resize(img,None,fx=scale,fy=scale)
            else:
                frame = cv.flip(img,1)
            display,found = pipeline.process(frame,width,boxes,mode)
            n += 1
            done = callback(display,found)
            cv.imshow(title,display)
            key = cv.waitKey(1) & 255
            if done or key in (27,81,113) or cv.getWindowProperty(title,cv.WND_PROP_VISIBLE)<1:
                break
            if key==32 and hasattr(callback,"start"):
                callback.start()
            if key in (66,98):
                boxes = not boxes
            if key in (77,109):
                mode = (mode+1)%3
            if args.frames and n>=args.frames:
                break
            ok,img = cap.read()
        print("Processed",n,"frames")
    finally:
        if cap is not None:
            cap.release()
        cv.destroyAllWindows()

