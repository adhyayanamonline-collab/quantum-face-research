"""Create reproducible identity-disjoint splits with 6 usable face crops per ID."""
import csv, io, random, zipfile, time
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import threading
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
local = threading.local()
cv2.setNumThreads(1)

def models():
    detector = cv2.FaceDetectorYN.create(str(ROOT/'models/face_detection_yunet_2023mar.onnx'),'',(178,218),.8,.3)
    encoder = cv2.FaceRecognizerSF.create(str(ROOT/'models/face_recognition_sface_2021dec.onnx'),'')
    return detector, encoder

def descriptor(detector, encoder, img):
    detector.setInputSize((img.shape[1],img.shape[0]))
    rows=detector.detect(img)[1]
    if rows is None: return None
    row=max(rows,key=lambda r:r[2]*r[3])
    if row[2]<45: return None
    d=encoder.feature(encoder.alignCrop(img,row)).reshape(128)
    return d/np.linalg.norm(d)

def extract(task):
    archive,key,photos=task
    if not hasattr(local,'net'): local.net=models()
    feats=[]; used=[]
    for name in photos[:12]:
        data=archive.read('img_align_celeba/img_align_celeba/'+name)
        img=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        d=descriptor(*local.net,img)
        if d is not None:
            feats.append(d); used.append(name)
            if len(feats)==6: return key,used,np.stack(feats)

def main():
    start=time.monotonic()
    ids=dict(row.split() for row in (DATA/'identity_CelebA.txt').read_text().splitlines())
    parts=[defaultdict(list) for _ in range(3)]
    with zipfile.ZipFile(DATA/'celeba-local.zip') as archive, ThreadPoolExecutor(4) as pool:
        for row in csv.DictReader(io.StringIO(archive.read('list_eval_partition.csv').decode())):
            name=row['image_id']
            parts[int(row['partition'])][ids[name]].append(name)
        for i in range(3):
            for j in range(i): assert parts[i].keys().isdisjoint(parts[j])
        for part,seed,count,split in [(0,869,1100,'fit'),(1,870,100,'cal'),(2,871,400,'test')]:
            dest=DATA/(split+'.npz')
            if dest.exists(): continue
            people=parts[part]
            rng=random.Random(seed)
            candidates=sorted(k for k,v in people.items() if len(v)>=6)
            rng.shuffle(candidates)
            print(split,len(candidates),'eligible',flush=True)
            rows=[]
            for i in range(0,len(candidates),40):
                tasks=[]
                for key in candidates[i:i+40]:
                    rng.shuffle(people[key])
                    tasks.append((archive,key,people[key]))
                for out in pool.map(extract,tasks):
                    if out is None: continue
                    rows.append(out)
                    if len(rows)%100==0: print(split,len(rows),round(time.monotonic()-start,1),'sec',flush=True)
                    if len(rows)==count: break
                if len(rows)==count: break
            if len(rows)!=count: raise ValueError('Too few usable identities')
            keys,names,x=map(np.array,zip(*rows))
            assert np.isfinite(x).all() and x.shape==(count,6,128)
            tmp=DATA/(split+'.tmp.npz')
            np.savez(tmp,ids=keys,images=names,x=x)
            tmp.replace(dest)
if __name__=='__main__': main()
