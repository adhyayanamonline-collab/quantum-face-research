"""Prepare independent full-face visibility labels from local WIDER annotations."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2

cv2.setNumThreads(1)
root=Path(r'D:\Quantum\Quantum_Face_Detector\detector_scratch\data\wider_raw')
def crops(item):
    path,boxes=item
    image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    h,w=image.shape
    out=[]
    for x,y,bw,bh,label in boxes:
        side=round(max(1.11*bw,.94*bh))
        if side>min(h,w):continue
        l=int(np.clip(x+bw/2-side/2,0,w-side))
        t=int(np.clip(y+bh/2-side/2,0,h-side))
        if x<=0 or y<=0 or x+bw>=w-1 or y+bh>=h-1:label=0
        out.append((cv2.resize(image[t:t+side,l:l+side],(32,32),interpolation=cv2.INTER_AREA),label))
    return out

for split,limit in [('val',850),('train',5700)]:
    items=[]
    with (root/f'wider_face_split/wider_face_{split}_bbx_gt.txt').open() as f:
        for name in f:
            if '.jpg' not in name:continue
            boxes=[]
            for _ in range(int(next(f))):
                x,y,w,h,blur,expression,light,invalid,occlusion,pose=map(int,next(f).split())
                if not invalid and h>=40 and w>=20 and blur<2:
                    boxes.append((x,y,w,h,int(occlusion==0 and pose==0)))
            if boxes:items.append((root/f'WIDER_{split}/images'/name.strip(),boxes[:10]))
    np.random.default_rng(87).shuffle(items)
    images=[];labels=[]
    with ThreadPoolExecutor(4) as workers:
        for i,group in enumerate(workers.map(crops,items[:limit])):
            for im,label in group:images.append(im);labels.append(label)
            if i%1000==0:print(split,i,len(images),sum(labels))
    np.savez(f'models_street/visibility_{split}.npz',images=np.array(images),labels=np.array(labels))
    print('saved',split,len(images),sum(labels))
