"""Continuous webcam preview using the calibrated HOG VQC and fixed windows."""
import argparse
import json

import cv2
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from benchmark_hog_scanner import FEATURE, ROOT, HogScanner, letterbox
from infer import LiveFrames, display


TITLE = "8-qubit HOG VQC | Live Face Detection"
MODEL = "HOG VQC"
THRESHOLDS = ROOT / "outputs/hog-full-frame-benchmark/thresholds.json"


def draw_face_boxes(frame, detections):
    for (x,y,w,h),_ in detections:
        cv2.rectangle(frame,(x,y),(x+w-1,y+h-1),(50,225,65),2)


def run(camera_id, scanner, threshold):
    if not 0<=threshold<=1:
        raise ValueError("Threshold must be in [0,1]")
    sequence,generation,analyzed=0,None,0
    panel=np.zeros((576,768,3),np.uint8)
    text="Waiting for webcam | Q quit"
    print(json.dumps(dict(mode=TITLE,camera=camera_id,threshold=threshold,learned_face_detector=False)),flush=True)
    try:
        with LiveFrames(camera_id) as camera:
            while True:
                frame,sequence,current_generation=camera.next(sequence)
                if current_generation!=generation:
                    generation=current_generation
                    panel.fill(0)
                    text="Waiting for webcam | Q quit"
                if frame is not None:
                    analyzed+=1
                    model_frame,_=letterbox(frame,[])
                    detections,ms=scanner.detect(model_frame,MODEL,threshold)
                    draw_face_boxes(model_frame,detections)
                    panel=cv2.resize(model_frame,(768,576),interpolation=cv2.INTER_LINEAR)
                    text=f"{ms:.0f} ms | Q quit"
                    if analyzed==1 or analyzed%20==0:
                        print(json.dumps(dict(frames=analyzed,source_size=list(frame.shape[:2][::-1]),
                                              face_boxes=len(detections),scan_ms=ms)),flush=True)
                if display(panel.copy(),text,delay=1,title=TITLE) in (27,ord("q")):
                    break
    finally:
        cv2.destroyAllWindows()
        print(json.dumps(dict(event="closed",frames=analyzed)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera",type=int,default=0)
    parser.add_argument("--threshold",type=float)
    args=parser.parse_args()
    threshold=args.threshold
    if threshold is None:
        threshold=json.loads(THRESHOLDS.read_text(encoding="utf-8"))[MODEL]
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    with threadpool_limits(limits=2):
        run(args.camera,HogScanner(FEATURE),threshold)


if __name__=="__main__":
    main()
