import cv2 as cv,numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
cv.setNumThreads(1)
root=Path(r'D:\Quantum\Quantum_Face_Detector\detector_scratch\data\wider_raw')
W,H=128,96

def make(entry):
    path,b,seed=entry
    rng=np.random.default_rng(seed)
    im=cv.imread(str(path))
    if im is None: return
    h,w=im.shape[:2]
    valid=b[(b[:,7]==0)&(b[:,3]>=36)&(b[:,2]>=20)&(b[:,8]<=1)]
    x,y,bw,bh=valid[rng.integers(len(valid)),:4]
    size=min(h,w*H/W,bh*H/rng.uniform(19,58))
    if bh/size>.85:return
    left=np.clip(x+bw/2-size*W/H*rng.uniform(.32,.68),0,w-size*W/H)
    top=np.clip(y+bh/2-size*rng.uniform(.34,.66),0,h-size)
    scale=H/size
    frame=cv.warpAffine(im,np.float32([[scale,0,-left*scale],[0,scale,-top*scale]]),(W,H))
    mask=np.zeros((H,W),np.uint8)
    for x,y,bw,bh,*rest in b:
        if rest[3] or bh*scale<6 or bw*scale<4:continue
        a,c=round((x+bw/2-left)*scale),round((y+bh*.52-top)*scale)
        rx,ry=bw*.48*scale,bh*.47*scale
        if not -rx<a<W+rx or not -ry<c<H+ry:continue
        for k,z in [(1.15,2),(.96,3),(.71,1)]:
            temp=np.zeros_like(mask)
            cv.ellipse(temp,(a,c),(round(rx*k),round(ry*k)),0,0,360,z,-1)
            if z==2:mask[(mask==0)&(temp>0)]=2
            if z==3:mask[(mask!=1)&(temp>0)]=3
            if z==1:mask[temp>0]=1
    if not np.any(mask==1) or not np.any(mask==0):return
    cv.grabCut(frame,mask,None,None,None,1,cv.GC_INIT_WITH_MASK)
    return frame,mask%2,path.name

def build(split,n):
    entries=[]
    with (root/'wider_face_split'/f'wider_face_{split}_bbx_gt.txt').open() as f:
        for line in f:
            if '.jpg' not in line:continue
            count=int(next(f))
            b=np.array([list(map(int,next(f).split())) for _ in range(count)])
            if count and np.any((b[:,7]==0)&(b[:,3]>=36)&(b[:,2]>=20)&(b[:,8]<=1)):
                entries.append((root/f'WIDER_{split}'/'images'/line.strip(),b,len(entries)+812))
    np.random.default_rng(51).shuffle(entries)
    data=[]
    with ThreadPoolExecutor(4) as pool:
        for item in pool.map(make,entries[:n+150]):
            if item is None:continue
            data.append(item)
            if len(data)%128==0:print(split,len(data),flush=True)
            if len(data)==n:break
    a,b,c=zip(*data)
    np.savez(split+'.npz',images=a,masks=b,names=c)
    print('saved',split,len(data))
if __name__=='__main__':
    build('val',256)
    build('train',1536)

