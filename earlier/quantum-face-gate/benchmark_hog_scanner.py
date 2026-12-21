"""Compare the HOG VQC and HOG logistic on a shared, no-YuNet full-frame scan."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from scipy.special import expit
from threadpoolctl import threadpool_limits

from benchmark_crop_features import image_vectors
from dynamic_quantum import suppress
from quantum_gate import VQC, to_angles
from train_scene_benchmark import BOXES, WIDTH, HEIGHT, calibrate, crop, iou, metric

ROOT = Path(__file__).resolve().parents[1]
FEATURE = ROOT/"outputs/vqc-crop-features"
BENCH = ROOT/"outputs/vqc-scene-benchmark"
MARKS = ROOT/"outputs/nyc-face-crops/face-crops.csv"
MODELS = ("HOG VQC","HOG logistic")


class HogScanner:
    def __init__(self, bundle):
        with np.load(bundle/"hog8_preprocess.npz",allow_pickle=False) as data:
            self.parameters = (data["mean"].copy(),data["components"].copy(),
                               float(data["minimum"]),float(data["maximum"]))
        with np.load(bundle/"hog_logistic.npz",allow_pickle=False) as data:
            self.coef = data["pca8_coef"].copy().ravel()
            self.intercept = float(data["pca8_intercept"].item())
        self.vqc = VQC()
        self.vqc.load_state_dict(torch.load(bundle/"hog8_weights.pt",map_location="cpu",weights_only=True))
        self.vqc.eval()

    def features(self, frame):
        hog = np.stack([image_vectors(crop(frame,box))[1] for box in BOXES])
        return to_angles(hog,*self.parameters)

    def scores(self, key, angles):
        if key == "HOG logistic":
            return expit(angles@self.coef+self.intercept)
        with torch.inference_mode():
            return torch.cat([self.vqc(batch).softmax(1)[:,1]
                              for batch in torch.from_numpy(angles).split(64)]).numpy()

    def scan(self, frame):
        start = perf_counter()
        features = self.features(frame)
        prep_ms = 1e3*(perf_counter()-start)
        findings, costs = {},{}
        for key in MODELS:
            start = perf_counter()
            scores = self.scores(key,features)
            costs[key] = dict(feature_ms=prep_ms,scorer_ms=1e3*(perf_counter()-start))
            findings[key] = suppress(BOXES,scores,0.)
        return findings,costs

    def detect(self, frame, key, threshold):
        """Run one scorer with the calibrated cutoff and overlap suppression."""
        if key not in MODELS:
            raise ValueError(f"Unknown scorer {key}")
        start=perf_counter()
        scores=self.scores(key,self.features(frame))
        detections=suppress(BOXES,scores,threshold)
        return detections,1e3*(perf_counter()-start)


def letterbox(frame, refs):
    h,w = frame.shape[:2]
    scale=min(WIDTH/w,HEIGHT/h)
    wi,hi = round(w*scale),round(h*scale)
    offset_x,offset_y = (WIDTH-wi)//2,(HEIGHT-hi)//2
    picture=np.zeros((HEIGHT,WIDTH,3),np.uint8)
    picture[offset_y:offset_y+hi,offset_x:offset_x+wi] = cv2.resize(frame,(wi,hi))
    boxes=[]
    for x,y,bw,bh in refs:
        left,top=round(x*scale)+offset_x,round(y*scale)+offset_y
        right,bottom=round((x+bw)*scale)+offset_x,round((y+bh)*scale)+offset_y
        if right>left and bottom>top:
            boxes.append([left,top,right-left,bottom-top])
    return picture,boxes


def read_at(cap,index):
    cap.set(cv2.CAP_PROP_POS_FRAMES,index)
    ok,image=cap.read()
    if not ok:
        raise ValueError(f"Could not decode frame {index}")
    return image


def street_marks():
    """Select one frame per time segment using original face size, with no classifier scores."""
    with MARKS.open(newline="",encoding="utf-8") as stream:
        frames=defaultdict(list)
        for row in csv.DictReader(stream):
            frames[int(row["source_frame"])].append(row)
    by_segment={}
    for index,rows in frames.items():
        t=float(rows[0]["source_seconds"])
        if not 200<=t<1960:
            continue
        best=max(int(r["w"])*int(r["h"]) for r in rows)
        segment=int((t-200)//220)
        if segment not in by_segment or best>by_segment[segment][0]:
            by_segment[segment]=(best,index,t,rows)
    if len(by_segment)!=8:
        raise ValueError("Expected annotated frames from eight street-video time segments")
    return [(frame,time,[[int(row[k]) for k in ("x","y","w","h")] for row in rows])
            for _,frame,time,rows in sorted(by_segment.values(),key=lambda item:item[1])]


def capture_frames(path, samples):
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open {path}")
    try:
        for frame,t,refs in samples:
            yield t,*letterbox(read_at(cap,frame),refs)
    finally:
        cap.release()


def load_demo():
    """Reuse saved offline references. The scan never queries a face detector."""
    entries=json.loads((BENCH/"two_person_scores.json").read_text(encoding="utf-8"))
    cap=cv2.VideoCapture(str(ROOT/"classical-video-recognition/demo/two-person-input.mp4"))
    if not cap.isOpened():
        raise ValueError("Could not open two-person input")
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        for row in entries:
            frame=read_at(cap,round(row["seconds"]*fps))
            canvas,_=letterbox(frame,[])
            yield row["seconds"],canvas,row["face_boxes"]
    finally:
        cap.release()


def record(scanner, frame, refs, name):
    findings,costs=scanner.scan(frame)
    reachable = iou(refs,BOXES).max(axis=1)>=.5 if refs else np.array([],dtype=bool)
    return dict(name=name,face_boxes=refs,findings=findings,costs=costs,
                reachable_count=int(reachable.sum()),
                reachable_reference=[ref for ref,keep in zip(refs,reachable,strict=True) if keep])


def draw_panel(frame,row,key,threshold):
    panel=frame.copy()
    refs=row["face_boxes"]
    for x,y,w,h in refs:
        cv2.rectangle(panel,(x,y),(x+w-1,y+h-1),(255,185,54),2)
    if key:
        candidates=[box for box,score in row["findings"][key] if score>=threshold]
        matches=iou(refs,candidates)
        used=set()
        for j,(x,y,w,h) in enumerate(candidates):
            valid=[k for k in range(len(refs)) if k not in used and matches[k,j]>=.5]
            if valid:
                used.add(max(valid,key=lambda k:matches[k,j]))
            color=(51,220,65) if valid else (73,75,255)
            cv2.rectangle(panel,(x,y),(x+w-1,y+h-1),color,2)
        title=f"{key} | {len(used)}/{len(refs)} matched | {len(candidates)-len(used)} extra"
    else:
        title=f"{row['name']} | {len(refs)} reference"
    header=np.full((32,WIDTH,3),31,np.uint8)
    cv2.putText(header,title,(8,21),cv2.FONT_HERSHEY_SIMPLEX,.48,(240,240,240),1,cv2.LINE_AA)
    return np.vstack((header,panel))


def experiment(args,scanner):
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((BENCH/"scene_manifest.json").read_text(encoding="utf-8"))
    groups={"validation":[],"composite_test":[],"two_person":[],"fresh_street":[]}
    for pos,row in enumerate(r for r in manifest if r["split"]!="train"):
        frame=cv2.imread(str(BENCH/row["image"]))
        if frame is None:
            raise ValueError(f"Missing benchmark image {row['image']}")
        group="validation" if row["split"]=="validation" else "composite_test"
        groups[group].append(record(scanner,frame,row["face_boxes"],row["scene"]))
        if (pos+1)%12==0:
            print(f"Scanned {pos+1} separate composite frames",flush=True)
    selected={}
    for key in MODELS:
        threshold,results=calibrate(groups["validation"],key)
        selected[key]=dict(threshold=threshold,validation=results)
    (out/"thresholds.json").write_text(json.dumps({k:v["threshold"] for k,v in selected.items()},indent=2),encoding="utf-8")
    examples=[]
    test_sources={"two_person":load_demo(),"fresh_street":capture_frames(args.street,street_marks())}
    for label, source in test_sources.items():
        for t,frame,refs in source:
            row=record(scanner,frame,refs,f"{label} {t:.1f}s")
            groups[label].append(row)
            if (label=="two_person" and t==3) or (label=="fresh_street" and len(groups[label]) in (1,4,8)):
                examples.append(np.hstack([draw_panel(frame,row,None,None)]+
                                          [draw_panel(frame,row,k,selected[k]["threshold"]) for k in MODELS]))
        print(f"Scanned {len(groups[label])} frames from {label}",flush=True)
    summary={"windows":len(BOXES),"models":selected,"groups":{}}
    for label,rows in groups.items():
        result={"references":sum(len(r["face_boxes"]) for r in rows),
                "reachable_references":sum(r["reachable_count"] for r in rows)}
        for key in MODELS:
            threshold=selected[key]["threshold"]
            stats=metric(rows,key,threshold)
            times=[row["costs"][key]["feature_ms"]+row["costs"][key]["scorer_ms"] for row in rows]
            stats["median_feature_and_scoring_ms"]=float(np.median(times))
            result[key]=stats
        summary["groups"][label]=result
    if examples and not cv2.imwrite(str(out/"HOG_Full_Frame_Examples.png"),np.vstack(examples)):
        raise ValueError("Comparison image could not be saved")
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (out/"frame_scores.json").write_text(json.dumps(groups),encoding="utf-8")
    print(json.dumps(summary),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,default=FEATURE)
    parser.add_argument("--street",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    with threadpool_limits(limits=2):
        experiment(args,HogScanner(args.bundle))


if __name__=="__main__":
    main()
