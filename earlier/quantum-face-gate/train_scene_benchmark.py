"""Train and compare no-YuNet window scorers on a source-separated scene benchmark."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from dynamic_quantum import suppress
from quantum_gate import PREPROCESS, VQC, pixels, to_angles

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "outputs/archive-vqc-pilot-20261118"
WALK = ROOT / "outputs/walking-vqc-review"
WIDTH, HEIGHT = 384, 288
SPLITS = {"train": (64, 32), "validation": (12, 12), "test": (12, 12)}
SIZES = (36, 48, 64, 80, 96, 120)
GRID = np.array([(x,y,w,h) for w in SIZES if (h:=round(w*1.4)) <= HEIGHT
                 for y in sorted(set(range(0,HEIGHT-h+1,h//2))|{HEIGHT-h})
                 for x in sorted(set(range(0,WIDTH-w+1,w//2))|{WIDTH-w})])
BOXES = [tuple(map(int, row)) for row in GRID]


def read_rows(path):
    with path.open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def decode(encoded, name):
    image = cv2.imdecode(np.frombuffer(encoded,np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {name}")
    return image


def crop(frame, box):
    x,y,w,h = box
    return frame[y:y+h,x:x+w]


def iou(refs, boxes):
    if not len(refs) or not len(boxes):
        return np.zeros((len(refs),len(boxes)))
    first = np.array(refs)[:,None,:]
    second = np.array(boxes)[None,:,:]
    wh = np.minimum(first[:,:,:2]+first[:,:,2:],second[:,:,:2]+second[:,:,2:])-np.maximum(first[:,:,:2],second[:,:,:2])
    area = np.maximum(wh,0).prod(axis=2)
    return area/(first[:,:,2:].prod(axis=2)+second[:,:,2:].prod(axis=2)-area)


def paste(frame, image, box, local_face, rng):
    x,y,w,h = box
    sx,sy,sw,sh = local_face
    scale = min(w/sw,h/sh) * rng.uniform(.92,1.04)
    iw, ih = max(1,round(image.shape[1]*scale)), max(1,round(image.shape[0]*scale))
    tile = cv2.resize(image,(iw,ih)).astype(np.float32)
    x0 = round(x+w/2-(sx+sw/2)*scale)
    y0 = round(y+h/2-(sy+sh/2)*scale)
    xx, yy = max(0,x0), max(0,y0)
    ex, ey = min(WIDTH,x0+iw), min(HEIGHT,y0+ih)
    if ex <= xx or ey <= yy:
        raise ValueError("Composite is outside the frame")
    ax, ay = np.minimum(np.arange(iw),np.arange(iw)[::-1]), np.minimum(np.arange(ih),np.arange(ih)[::-1])
    alpha = np.minimum(1,np.minimum(ay[:,None],ax[None,:])/max(1,min(iw,ih)*.16))[...,None]
    patch = np.s_[yy-y0:ey-y0,xx-x0:ex-x0]
    frame[yy:ey,xx:ex] = np.rint(alpha[patch]*tile[patch]+(1-alpha[patch])*frame[yy:ey,xx:ex]).astype(np.uint8)
    left, top = max(0,round(x0+sx*scale)), max(0,round(y0+sy*scale))
    right,bottom = min(WIDTH,round(x0+(sx+sw)*scale)),min(HEIGHT,round(y0+(sy+sh)*scale))
    return [left,top,right-left,bottom-top]


def surface_candidates():
    anchors = [box for box in BOXES if 48<=box[2]<=96 and
               box[0]>=box[2]*.30 and box[0]+box[2]*1.30<WIDTH and
               box[1]>=box[3]*.20 and box[1]+box[3]*1.20<HEIGHT]
    assert anchors
    return anchors


def backgrounds(archive, rng):
    classes = {"airplane","car","cat","dog","flower","fruit","motorbike"}
    names = sorted(n for n in archive.namelist() if n.startswith("natural_images/")
                   and n.lower().endswith(".jpg") and n.split("/")[1] in classes)
    rng.shuffle(names)
    seen = set()
    for name in names:
        data = archive.read(name)
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        yield name,digest,decode(data,name)


def make_frames(celeba_path, backgrounds_path, out, rng):
    faces = defaultdict(list)
    for row in read_rows(PILOT/"split.csv"):
        if row["source"]=="celeba" and row["label"]=="1":
            faces[row["split"]].append(row)
    anchors = surface_candidates()
    manifest = []
    with ZipFile(celeba_path) as celeba, ZipFile(backgrounds_path) as natural:
        sources = backgrounds(natural,rng)
        for split,(positive,negative) in SPLITS.items():
            rng.shuffle(faces[split])
            for idx in range(positive+negative):
                image_id = f"{split}_{idx:03d}"
                bg,bg_hash,picture = next(sources)
                frame = cv2.resize(picture,(WIDTH,HEIGHT))
                target = anchors[int(rng.integers(len(anchors)))]
                entry = dict(scene=image_id,split=split,background=bg,background_sha256=bg_hash,face_boxes=[])
                if idx < positive:
                    source = faces[split][idx]
                    member = f"img_align_celeba/img_align_celeba/{source['id']}"
                    picture = decode(celeba.read(member),member)
                    actual = paste(frame,picture,target,list(map(int,source["crop_xywh"].split(","))),rng)
                    entry.update(face_source=source["id"],face_group=source["group"],face_boxes=[actual])
                else:
                    # Paste a face-free tile in some negative scenes using the same blend.
                    if idx % 2 == 0:
                        name,digest,picture = next(sources)
                        h,w = picture.shape[:2]
                        paste(frame,picture,target,(w//4,h//4,w//2,h//2),rng)
                        entry.update(negative_insert=name,negative_insert_sha256=digest)
                p = out/"frames"/f"{image_id}.jpg"
                if not cv2.imwrite(str(p),frame,[cv2.IMWRITE_JPEG_QUALITY,94]):
                    raise ValueError(f"Could not write {p}")
                entry["image"] = p.relative_to(out).as_posix()
                manifest.append(entry)
    identities = defaultdict(set)
    used_bg = set()
    for row in manifest:
        if "face_group" in row: identities[row["face_group"]].add(row["split"])
        for key in ("background_sha256","negative_insert_sha256"):
            if key in row:
                assert row[key] not in used_bg
                used_bg.add(row[key])
    assert all(len(splits)==1 for splits in identities.values())
    return manifest


def training_data(out, manifest, rng):
    raw, labels, sample_rows = [], [], []
    def add(img, label, source, box, origin):
        raw.append(np.rint(pixels(img)*255).astype(np.uint8))
        labels.append(label)
        sample_rows.append(dict(scene=source,label=label,x=box[0],y=box[1],w=box[2],h=box[3],origin=origin))

    for row in manifest:
        if row["split"] != "train":
            continue
        frame = cv2.imread(str(out/row["image"]))
        refs = row["face_boxes"]
        overlap = iou(refs,BOXES).max(axis=0) if refs else np.zeros(len(BOXES))
        options = np.flatnonzero(overlap>=.50)
        for idx in rng.choice(options,min(5,len(options)),replace=False):
            add(crop(frame,BOXES[idx]),1,row["scene"],BOXES[idx],"composite")
        if refs:
            x,y,w,h = refs[0]
            exclusion = [[x-w*.15,y-h*.15,w*1.3,h*1.3]]
            negatives = np.flatnonzero(iou(exclusion,BOXES)[0]==0)
        else:
            negatives = np.arange(len(BOXES))
        for idx in rng.choice(negatives,min(5,len(negatives)),replace=False):
            add(crop(frame,BOXES[idx]),0,row["scene"],BOXES[idx],"composite")
    for row in read_rows(WALK/"hard_negatives.csv"):
        img = cv2.imread(str(WALK/"candidate_negatives"/row["file"]))
        if img is None or row["label_status"]!="visually_reviewed_no_visible_face":
            raise ValueError("Unreviewed or unreadable walking crop")
        h,w = img.shape[:2]
        cw = min(w,round(h/1.4))
        left = (w-cw)//2
        add(img[:,left:left+cw],0,"walking",tuple(int(row[k]) for k in ("x","y","w","h")),row["file"])
    return np.stack(raw),np.array(labels),sample_rows


def angles_from_raw(raw, pca, lo, hi):
    return to_angles(raw,pca.mean_,pca.components_,lo,hi)


def train(raw, labels, epochs):
    pca = PCA(8,svd_solver="randomized",random_state=42)
    features = raw.astype(np.float32)/255
    pca.fit(features)
    projected = pca.transform(features)
    lo,hi = map(float,(projected.min(),projected.max()))
    angles = angles_from_raw(features,pca,lo,hi)
    classical = LogisticRegression(class_weight="balanced",random_state=42,max_iter=400).fit(angles,labels)
    vqc = VQC()
    weights = len(labels)/(2*np.bincount(labels))
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32))
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(angles),torch.from_numpy(labels)),
                                        batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(42))
    optimizer = torch.optim.Adam(vqc.parameters(),lr=.015)
    history = []
    for epoch in range(epochs):
        total = 0.
        for batch,target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(vqc(batch),target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            total += loss.item()*len(batch)
        history.append(total/len(labels))
        print(f"Epoch {epoch+1}/{epochs} | loss {history[-1]:.4f}",flush=True)
    return pca,lo,hi,vqc.eval(),classical,history


def frame_scores(frame, pca,lo,hi, vqc, classical):
    scores = {"VQC":[],"Logistic":[]}
    for start in range(0,len(BOXES),64):
        raw = np.stack([pixels(crop(frame,box)) for box in BOXES[start:start+64]])
        angles = angles_from_raw(raw,pca,lo,hi)
        with torch.inference_mode():
            scores["VQC"].extend(vqc(torch.from_numpy(angles)).softmax(1)[:,1].tolist())
        scores["Logistic"].extend(classical.predict_proba(angles)[:,1].tolist())
    return {key:suppress(BOXES,np.array(values),0.) for key,values in scores.items()}


def metric(records, key, threshold):
    totals = Counter()
    for row in records:
        selected = [box for box,score in row["findings"][key] if score>=threshold]
        refs = row["face_boxes"]
        scores = iou(refs,selected)
        matched = set()
        hits = 0
        for column in range(len(selected)):
            available = [k for k in range(len(refs)) if k not in matched and scores[k,column]>=.5]
            if available:
                matched.add(max(available,key=lambda k:scores[k,column]))
                hits += 1
        totals.update(frames=1,faces=len(refs),matched=hits,false_boxes=len(selected)-hits,
                      empty_frames=int(not refs),empty_alarms=int(not refs and bool(selected)))
    totals["false_boxes_per_frame"] = totals["false_boxes"]/totals["frames"]
    return dict(totals)


def calibrate(records,key):
    # Fix the false-box budget before examining the test scenes.
    trials = [(float(t),metric(records,key,t)) for t in np.r_[np.linspace(.0,1.0,151),1.000001]]
    eligible = [(t,m) for t,m in trials if m["false_boxes_per_frame"]<=.5]
    return max(eligible,key=lambda x:(x[1]["matched"],-x[1]["false_boxes"],-x[0]))


def evaluate(out,manifest,trained):
    pca,lo,hi,vqc,classical,_ = trained
    rows = []
    for index,row in enumerate(r for r in manifest if r["split"]!="train"):
        frame = cv2.imread(str(out/row["image"]))
        saved = dict(row,findings=frame_scores(frame,pca,lo,hi,vqc,classical))
        rows.append(saved)
        if (index+1)%12==0: print(f"Scored {index+1} calibration/test frames",flush=True)
    validation = [x for x in rows if x["split"]=="validation"]
    test = [x for x in rows if x["split"]=="test"]
    results = {}
    for key in ("VQC","Logistic"):
        threshold,vm = calibrate(validation,key)
        results[key] = dict(threshold=threshold,validation=vm,test=metric(test,key,threshold))
    for key in results:
        metrics = results[key]
        print(f"{key} threshold {metrics['threshold']:.4f} | {metrics['test']}",flush=True)
    geometry = sum(int(iou(r["face_boxes"],BOXES).max()>=.5) for r in test if r["face_boxes"])
    return rows,results,geometry


def video_checks(out,trained,results):
    """Separate video check. YuNet is used strictly for provisional reference boxes."""
    import sys
    sys.path.insert(0,str(ROOT/"classical-video-recognition/live"))
    from live_faces import DEFAULT_DETECTOR

    pca,lo,hi,vqc,classical,_ = trained
    detector = cv2.FaceDetectorYN_create(str(DEFAULT_DETECTOR),"",(WIDTH,HEIGHT),.7)
    # Only previously available test clips are read. The tracked walking clip is excluded.
    sources = {
        "lobby": (ROOT/"outputs/facenet-live-check/bystanders-test.mp4",(0,1,2,3,4)),
        "two_person": (ROOT/"classical-video-recognition/demo/two-person-input.mp4",(1,3,5)),
    }
    output = {}
    for label,(path,times) in sources.items():
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"Cannot open {path}")
        rows = []
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            for seconds in times:
                capture.set(cv2.CAP_PROP_POS_FRAMES,round(seconds*fps))
                ok,frame = capture.read()
                if not ok:
                    raise ValueError(f"Could not read {label} at {seconds}s")
                # Letterbox to preserve face shape instead of stretching the source.
                h,w = frame.shape[:2]
                scale = min(WIDTH/w,HEIGHT/h)
                iw,ih = round(w*scale),round(h*scale)
                fitted = cv2.resize(frame,(iw,ih))
                x,y = (WIDTH-iw)//2,(HEIGHT-ih)//2
                canvas = np.zeros((HEIGHT,WIDTH,3),np.uint8)
                canvas[y:y+ih,x:x+iw] = fitted
                detector.setInputSize((w,h))
                _,refs = detector.detect(frame)
                references = []
                for box in [] if refs is None else refs:
                    bx,by,bw,bh = box[:4]
                    left,top = max(0,round(bx*scale)+x),max(0,round(by*scale)+y)
                    right,bottom = min(WIDTH,round((bx+bw)*scale)+x),min(HEIGHT,round((by+bh)*scale)+y)
                    if right>left and bottom>top:
                        references.append([left,top,right-left,bottom-top])
                rows.append(dict(seconds=seconds,face_boxes=references,
                                 findings=frame_scores(canvas,pca,lo,hi,vqc,classical)))
        finally:
            capture.release()
        output[label] = {key:metric(rows,key,results[key]["threshold"]) for key in results}
        output[label]["grid_reachable"] = sum(int(value>=.5) for row in rows
                                               for value in iou(row["face_boxes"],BOXES).max(axis=1))
        output[label]["reference_counts"] = [len(r["face_boxes"]) for r in rows]
        (out/f"{label}_scores.json").write_text(json.dumps(rows),encoding="utf-8")
        print(f"{label} check | {output[label]}",flush=True)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--celeba",required=True,type=Path)
    parser.add_argument("--backgrounds",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--epochs",type=int,default=10)
    args=parser.parse_args()
    if args.epochs<1:
        parser.error("Epoch count must be positive")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    rng=np.random.default_rng(42)
    out=args.output.resolve()
    (out/"frames").mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    manifest=make_frames(args.celeba,args.backgrounds,out,rng)
    (out/"scene_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    raw,labels,samples=training_data(out,manifest,rng)
    with (out/"training_windows.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(samples[0]));writer.writeheader();writer.writerows(samples)
    print(f"Prepared {len(manifest)} scenes and {len(labels)} training windows: {np.bincount(labels).tolist()}",flush=True)
    with threadpool_limits(limits=2):
        trained=train(raw,labels,args.epochs)
        del raw
        rows,results,geometry=evaluate(out,manifest,trained)
        videos=video_checks(out,trained,results)
    pca,lo,hi,vqc,logistic,history=trained
    model=out/"model"
    model.mkdir()
    torch.save(vqc.state_dict(),model/"weights.pt")
    np.savez_compressed(model/"preprocess.npz",mean=pca.mean_,components=pca.components_,minimum=lo,maximum=hi)
    np.savez_compressed(model/"logistic.npz",coef=logistic.coef_,intercept=logistic.intercept_)
    metadata=dict(preprocess=PREPROCESS,architecture="vqc8x3-z2-linear2-v1",
                  threshold=results["VQC"]["threshold"],simulator="default.qubit",labels={"0":"Non-face","1":"Face"},
                  geometry="384x288 letterbox, portrait window grid from train_scene_benchmark.py")
    (model/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    summary=dict(synthesized_scenes={name:dict(face=p,empty=n) for name,(p,n) in SPLITS.items()},
                 train_crop_counts={"nonface":int((labels==0).sum()),"face":int((labels==1).sum())},
                 proposals=len(BOXES),test_faces_with_matching_window=geometry,results=results,
                 videos=videos,loss=history,elapsed_seconds=perf_counter()-start)
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (out/"evaluation_scores.json").write_text(json.dumps(rows),encoding="utf-8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
