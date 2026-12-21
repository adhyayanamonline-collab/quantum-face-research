"""Compare pixel and HOG features on held-out video crops with a fixed training set."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import sys

import cv2
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from quantum_gate import QuantumGate, VQC, pixels, to_angles


ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "outputs/vqc-scene-benchmark"
WALK = ROOT / "outputs/walking-vqc-review"
OUT = ROOT / "outputs/vqc-crop-features"
HOG = cv2.HOGDescriptor((64,64),(16,16),(8,8),(8,8),9)


def records(file):
    with file.open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def cut(frame, box):
    x,y,w,h = box
    return frame[y:y+h,x:x+w]


def image_vectors(image):
    raw = pixels(image)
    gray = np.rint(raw.reshape(128,128)*255).astype(np.uint8)
    hog = HOG.compute(cv2.resize(gray,(64,64),interpolation=cv2.INTER_AREA)).ravel()
    return raw,hog


def matrices(images):
    a,b = zip(*(image_vectors(img) for img in images))
    return np.stack(a),np.stack(b)


def train_rows():
    labels, vectors = [], []
    cached = None
    for row in records(BENCH/"training_windows.csv"):
        if row["origin"]=="composite":
            if cached != row["scene"]:
                cached = row["scene"]
                frame = cv2.imread(str(BENCH/"frames"/f"{cached}.jpg"))
            patch = cut(frame,tuple(int(row[k]) for k in ("x","y","w","h")))
        else:
            patch = cv2.imread(str(WALK/"candidate_negatives"/row["origin"]))
            h,w = patch.shape[:2]
            width = min(w,round(h/1.4))
            start = (w-width)//2
            patch = patch[:,start:start+width]
        vectors.append(image_vectors(patch))
        labels.append(int(row["label"]))
    pixels_matrix,hog_matrix = map(np.stack,zip(*vectors))
    return pixels_matrix,hog_matrix,np.array(labels)


def clip_box(raw,width,height):
    x,y,w,h = map(float,raw)
    x0,y0 = max(0,round(x)),max(0,round(y))
    x1,y1 = min(width,round(x+w)),min(height,round(y+h))
    return x0,y0,x1-x0,y1-y0


def overlap(a,b):
    x,y,w,h = a
    u,v,s,t = b
    return max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))


def proposals(frame,references,rng):
    height,width = frame.shape[:2]
    exclusions = [(x-w//3,y-h//3,w+2*(w//3),h+2*(h//3)) for x,y,w,h in references]
    shapes = [(w,h) for x,y,w,h in references if min(w,h)>=14]
    if not shapes:
        return [],[]
    patches,boxes = [],[]
    for _ in range(600):
        w,h = shapes[int(rng.integers(len(shapes)))]
        x,y = int(rng.integers(max(1,width-w+1))),int(rng.integers(max(1,height-h+1)))
        rect = x,y,w,h
        if any(overlap(rect,b) for b in exclusions):
            continue
        patch = cut(frame,rect)
        # Ignore synthetic black bars. Keep dark areas with actual variation.
        if patch.size == 0 or (patch==0).mean()>.35 or patch.std()<4.5:
            continue
        boxes.append(rect)
        patches.append(patch)
        if len(boxes)==32:
            break
    return patches,boxes


def video_crops(gate):
    sys.path.insert(0,str(ROOT/"classical-video-recognition/live"))
    from live_faces import DEFAULT_DETECTOR
    detector = cv2.FaceDetectorYN_create(str(DEFAULT_DETECTOR),"",(320,320),.7)
    sources = {
        "two_person": (ROOT/"classical-video-recognition/demo/two-person-input.mp4",(3,)),
        "lobby": (ROOT/"outputs/facenet-live-check/bystanders-test.mp4",(0,1,2,3)),
    }
    rng = np.random.default_rng(71)
    items, patches = [], []
    for label,(path,times) in sources.items():
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Could not open {path}")
        try:
            for seconds in times:
                cap.set(cv2.CAP_PROP_POS_FRAMES,round(seconds*cap.get(cv2.CAP_PROP_FPS)))
                ok,frame = cap.read()
                if not ok:
                    raise ValueError(f"Unreadable frame {label} {seconds}s")
                h,w = frame.shape[:2]
                detector.setInputSize((w,h))
                _,raw = detector.detect(frame)
                refs = [clip_box(row[:4],w,h) for row in ([] if raw is None else raw)]
                refs = [row for row in refs if min(row[2:])>=14]
                bg, boxes = proposals(frame,refs,rng)
                def add(img, box, category, value):
                    idx = len(items)
                    target = f"crops/{idx:03d}_{label}_{category}.jpg"
                    if not cv2.imwrite(str(OUT/target),img,[cv2.IMWRITE_JPEG_QUALITY,96]):
                        raise ValueError(f"Could not write {target}")
                    items.append(dict(clip=label,time=seconds,label=value,stratum=category,box=box,file=target))
                    patches.append(img.copy())
                for box in refs:
                    add(cut(frame,box),box,"face",1)
                if len(bg):
                    scores = gate.probabilities(bg,64)
                    ranked = sorted(range(len(bg)),key=lambda i:float(scores[i]),reverse=True)
                    hard = []
                    for idx in ranked:
                        if all(overlap(boxes[idx],boxes[j]) <= .3*min(boxes[idx][2]*boxes[idx][3],
                                                                        boxes[j][2]*boxes[j][3]) for j in hard):
                            hard.append(idx)
                        if len(hard)==4:
                            break
                    for idx in hard:
                        add(bg[idx],boxes[idx],"hard",0)
                    remaining = [i for i in range(len(bg)) if i not in hard]
                    for idx in rng.choice(remaining,min(4,len(remaining)),replace=False):
                        add(bg[idx],boxes[idx],"random",0)
        finally:
            cap.release()
    return items,patches


def train_hog_vqc(angles, labels):
    torch.manual_seed(42)
    model = VQC()
    sampler = torch.Generator().manual_seed(42)
    train = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(angles),torch.from_numpy(labels)),
        batch_size=32,shuffle=True,generator=sampler)
    w = len(labels)/(2*np.bincount(labels))
    loss = torch.nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(),lr=.015)
    history = []
    for epoch in range(10):
        total = 0.
        for batch,y in train:
            optimizer.zero_grad(set_to_none=True)
            cost = loss(model(batch),y)
            if not torch.isfinite(cost):
                raise FloatingPointError("Nonfinite VQC loss")
            cost.backward()
            optimizer.step()
            total += cost.item()*len(batch)
        history.append(total/len(labels))
        if epoch in (0,4,9):
            print(f"HOG VQC epoch {epoch+1}/10 | loss {history[-1]:.4f}",flush=True)
    return model.eval(),history


def auc_report(items, scores):
    labels=np.array([row["label"] for row in items])
    fractions={}
    for stratum in ("all","hard","random"):
        choose = np.array([stratum=="all" or row["label"]==1 or row["stratum"]==stratum for row in items])
        fractions[stratum]={"auc":float(roc_auc_score(labels[choose],scores[choose])),
                            "n_faces":int(labels[choose].sum()),"n_background":int((labels[choose]==0).sum())}
    for clip in ("two_person","lobby"):
        choose=np.array([row["clip"]==clip for row in items])
        fractions[clip]={"auc":float(roc_auc_score(labels[choose],scores[choose])),
                         "n_faces":int(labels[choose].sum()),"n_background":int((labels[choose]==0).sum())}
    return fractions


def main():
    (OUT/"crops").mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    pilot=QuantumGate(BENCH/"model")
    tx,th,labels=train_rows()
    items,patches=video_crops(pilot)
    assert len({item["clip"] for item in items})==2
    x,h=matrices(patches)
    print(f"Training windows {len(labels)}, video crops {len(items)}",flush=True)
    with threadpool_limits(limits=2):
        transform=PCA(8,svd_solver="randomized",random_state=42).fit(th)
        projected=transform.transform(th)
        low,high=float(projected.min()),float(projected.max())
        a=to_angles(th,transform.mean_,transform.components_,low,high)
        ha=to_angles(h,transform.mean_,transform.components_,low,high)
        hog8=LogisticRegression(class_weight="balanced",max_iter=500,random_state=42).fit(a,labels)
        hog_full=LogisticRegression(class_weight="balanced",max_iter=500,random_state=42).fit(th,labels)
        quantum,history=train_hog_vqc(a,labels)
    with np.load(BENCH/"model/logistic.npz",allow_pickle=False) as data:
        angles=to_angles(x,pilot.mean,pilot.components,pilot.minimum,pilot.maximum)
        old_log=1/(1+np.exp(-(angles@data["coef"].T+data["intercept"]).ravel()))
    with torch.inference_mode():
        new_q=torch.cat([quantum(batch).softmax(1)[:,1] for batch in torch.from_numpy(ha).split(32)]).numpy()
    output={
        "Pixel PCA-8 VQC":pilot.probabilities(patches,32),
        "Pixel PCA-8 logistic":old_log,
        "HOG PCA-8 VQC":new_q,
        "HOG PCA-8 logistic":hog8.predict_proba(ha)[:,1],
        "Full HOG logistic":hog_full.predict_proba(h)[:,1],
    }
    for name,scores in output.items():
        for row,score in zip(items,scores,strict=True):
            row[name]=float(score)
    metrics={name:auc_report(items,score) for name,score in output.items()}
    summary={"training_windows":len(labels),"training_face_windows":int(labels.sum()),
             "scenes":{"two_person":"1 constructed frame with two source photos","lobby":"4 sampled frames"},
             "evaluation_faces":sum(row["label"] for row in items),
             "evaluation_backgrounds":sum(row["label"]==0 for row in items),
             "metrics":metrics,"hog_vqc_loss":history,
             "limitations":"Offline YuNet boxes are provisional reference faces. Background crops include random examples and hard examples ranked by Pixel PCA-8 VQC. Video crops are correlated."}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (OUT/"crop_scores.json").write_text(json.dumps(items,indent=2),encoding="utf-8")
    torch.save(quantum.state_dict(),OUT/"hog8_weights.pt")
    np.savez_compressed(OUT/"hog8_preprocess.npz",mean=transform.mean_,components=transform.components_,minimum=low,maximum=high)
    np.savez_compressed(OUT/"hog_logistic.npz",pca8_coef=hog8.coef_,pca8_intercept=hog8.intercept_,
                        full_coef=hog_full.coef_,full_intercept=hog_full.intercept_)
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
