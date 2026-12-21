import cv2, numpy as np, zipfile, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
data=Path(r'D:\Quantum\Quantum_Face_Detector\detector_scratch\data')
out=Path('models_street')
out.mkdir(exist_ok=True)

def read(split):
    items=[]
    with (data/f'wider_raw/wider_face_split/wider_face_{split}_bbx_gt.txt').open() as f:
        for name in f:
            if '.jpg' not in name: continue
            n=int(next(f))
            boxes=np.array([list(map(int,next(f).split())) for _ in range(n)])
            if n and any((boxes[:,3]>=28)&(boxes[:,7]==0)):
                items.append((name.strip(),boxes))
    return items

def sample(args):
    seed,name,b,split=args
    rng=np.random.default_rng(seed)
    img=cv2.imread(str(data/f'wider_raw/WIDER_{split}/images'/name),0)
    if img is None: raise ValueError(name)
    h,w=img.shape
    good=b[(b[:,3]>=28)&(b[:,7]==0)&(b[:,2]>=12)]
    result=[]
    for x,y,bw,bh,*_ in rng.permutation(good)[:4]:
        side=round(max(bw*1.11,bh*.94))
        if side>min(w,h):continue
        left=int(np.clip(x+bw/2-side/2,0,w-side)); top=int(np.clip(y+bh/2-side/2,0,h-side))
        for trial in range(25):
            nx=rng.integers(w-side+1); ny=rng.integers(h-side+1)
            if np.any((b[:,0]<nx+side)&(b[:,1]<ny+side)&(b[:,0]+b[:,2]>nx)&(b[:,1]+b[:,3]>ny)): continue
            if img[ny:ny+side,nx:nx+side].std()<6: continue
            result.extend([(left,top,side),(nx,ny,side)])
            break
    if not result:return []
    if split=='val':
        g=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(img)
        enhanced=cv2.LUT(g,((np.arange(256)/255)**(1/1.2)*255).astype('uint8'))
    return [(cv2.resize(img[y:y+s,x:x+s],(64,64),interpolation=cv2.INTER_AREA),
           cv2.resize(enhanced[y:y+s,x:x+s],(128,128),interpolation=cv2.INTER_AREA) if split=='val' else 0) for x,y,s in result]

for split,limit in [('val',850)]:
    items=read(split)
    np.random.default_rng(2026).shuffle(items)
    print(split,len(items))
    images=[];old=[]
    with ThreadPoolExecutor(3) as pool:
        for i,result in enumerate(pool.map(sample,[(i+50000*(split=='val'),n,b,split) for i,(n,b) in enumerate(items[850:850+limit])])):
            for im,g in result:
                images.append(im);old.append(g)
            if i%500==0:print(i,len(images))
    np.savez(out/'holdout.npz',images=np.array(images),old=np.array(old),y=np.tile([1,0],len(images)//2))
    print(split,'saved',len(images))
