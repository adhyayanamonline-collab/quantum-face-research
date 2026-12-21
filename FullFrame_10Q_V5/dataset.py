from pathlib import Path
import cv2 as cv, numpy as np, zipfile
from concurrent.futures import ThreadPoolExecutor
cv.setNumThreads(1)
root=Path(r'D:\Quantum\Quantum_Face_Detector\detector_scratch\data')

def collect(split,limit):
    annotations={}
    with (root/f'wider_raw/wider_face_split/wider_face_{split}_bbx_gt.txt').open() as f:
        for line in f:
            if '.jpg' not in line:continue
            boxes=[]
            for _ in range(int(next(f))):
                x,y,w,h,blur,expr,light,bad,occ,pose=map(int,next(f).split())
                if bad or w<20 or h<32 or blur>=2:continue
                boxes.append((x,y,w,h,occ,pose))
            if boxes:annotations[line.strip()]=boxes
    z=zipfile.ZipFile(root/f'downloads/WIDER_{split}.zip')
    files=[n for n in z.namelist() if n.removeprefix(f'WIDER_{split}/images/') in annotations]
    np.random.default_rng(351).shuffle(files)
    def worker(item):
        i,name=item
        rng=np.random.default_rng(i+6700)
        img=cv.imdecode(np.frombuffer(z.read(name),np.uint8),cv.IMREAD_REDUCED_COLOR_2)
        if img is None:return []
        h,w=img.shape[:2]
        patches=[]
        for x,y,bw,bh,occ,pose in annotations[name.removeprefix(f'WIDER_{split}/images/')][:7]:
            full=occ==0 and pose==0 and x>0 and y>0 and x+bw<2*w-2 and y+bh<2*h-2
            s=max(bw,bh)*rng.uniform(1.24,1.70)*.5
            a,b=np.array([x+bw/2,y+bh*.52])*.5+s*rng.uniform(-.06,.06,2)
            r=48/s
            crop=cv.warpAffine(img,np.float32([[r,0,24-a*r],[0,r,24-b*r]]),(48,48),borderMode=cv.BORDER_REPLICATE)
            patches.append((crop,2 if full else 1,i,occ,pose))
        return patches
    rows=[]
    with ThreadPoolExecutor(5) as pool:
        for i in range(0,min(len(files),limit),384):
            for crops in pool.map(worker,enumerate(files[i:min(i+384,limit)],i)):rows.extend(crops)
            print(split,i,len(rows),flush=True)
    a,y,groups,occ,pose=zip(*rows)
    print(split,'classes',np.bincount(y),flush=True)
    np.savez(split+'.npz',images=a,labels=y,groups=groups,occ=occ,pose=pose)

if __name__=='__main__':
    collect('train',6200)
    collect('val',1600)
