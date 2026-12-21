from pathlib import Path
import numpy as np,cv2 as cv,zipfile,io
from concurrent.futures import ThreadPoolExecutor
cv.setNumThreads(1)
root=Path(r'D:\Quantum\Quantum_Face_Detector\detector_scratch\data')
def labels(im,boxes):
    # Per-pixel mask and face-center targets at stride 4.
    mask=np.zeros((64,64),np.uint8)
    heat=np.zeros((16,16),np.uint8)
    for x,y,w,h in boxes:
        if min(w,h)<4 or x+w<=0 or y+h<=0 or x>=64 or y>=64:continue
        cx,cy=x+w*.5,y+h*.52
        cv.ellipse(mask,(round(cx),round(cy)),(max(1,round(w*.48)),max(1,round(h*.47))),0,0,360,1,-1)
        cv.ellipse(heat,(int(cx//4),int(cy//4)),(max(1,round(w/13)),max(1,round(h/13))),0,0,360,1,-1)
    return mask,heat

def celeba():
    rng=np.random.default_rng(731)
    z=zipfile.ZipFile('../Quantum_Face_10Q/downloads/celeba-local.zip')
    lines=z.read('list_landmarks_align_celeba.csv').decode().splitlines()[1:8193]
    images=[];masks=[];centers=[];points=[]
    for line in lines:
        name,*p=line.split(',')
        im=cv.imdecode(np.frombuffer(z.read('img_align_celeba/img_align_celeba/'+name),np.uint8),1)
        pts=np.float32(p).reshape(5,2)
        eye=pts[:2].mean(0)
        lip=pts[3:].mean(0)
        center=.61*eye+.39*lip
        height=np.clip((lip[1]-eye[1])*2.65,84,134)
        s=rng.uniform(21,54)/height
        target=rng.uniform(17,47,2)
        mat=cv.getRotationMatrix2D(tuple(center),rng.uniform(-16,16),s)
        mat[:,2]+=target-center
        # Far reflections can duplicate the face. Replace outer padding by edge extension.
        frame=cv.warpAffine(im,mat,(64,64),borderMode=cv.BORDER_REPLICATE)
        transformed=pts@mat[:,:2].T+mat[:,2]
        h=s*height;w=.78*h
        a,b=labels(frame,[(target[0]-w/2,target[1]-h/2,w,h)])
        images.append(frame);masks.append(a);centers.append(b);points.append(transformed)
    np.savez('celeba.npz',images=images,masks=masks,centers=centers,points=np.float32(points))
    print('CelebA',len(images),flush=True)

def wider():
    rng=np.random.default_rng(155)
    annotations={}
    with (root/'wider_raw/wider_face_split/wider_face_train_bbx_gt.txt').open() as f:
        for name in f:
            if '.jpg' not in name:continue
            n=int(next(f))
            b=np.array([list(map(int,next(f).split())) for _ in range(n)])
            if n: annotations[name.strip()]=b
    z=zipfile.ZipFile(root/'downloads/WIDER_train.zip')
    entries=[e for e in z.namelist() if e.removeprefix('WIDER_train/images/') in annotations]
    def worker(entry):
        i,name=entry
        rng=np.random.default_rng(551+i)
        b=annotations[name.removeprefix('WIDER_train/images/')]
        img=cv.imdecode(np.frombuffer(z.read(name),np.uint8),cv.IMREAD_REDUCED_COLOR_2)
        if img is None:return [],[]
        h,w=img.shape[:2]
        boxes=b[:,:4].astype(float)*.5
        good=boxes[(b[:,7]==0)&(b[:,8]<=1)&(b[:,2]>=16)&(b[:,3]>=24)]
        neg=[];pos=[]
        for trial in range(15):
            side=int(rng.uniform(.18,.62)*min(h,w))
            if side<12:continue
            x,y=rng.integers(w-side+1),rng.integers(h-side+1)
            if np.any((boxes[:,0]<x+side)&(boxes[:,1]<y+side)&(boxes[:,0]+boxes[:,2]>x)&(boxes[:,1]+boxes[:,3]>y)):continue
            neg.append(cv.resize(img[y:y+side,x:x+side],(64,64),interpolation=cv.INTER_AREA))
            if len(neg)>=2:break
        for x,y,bw,bh in rng.permutation(good)[:2]:
            side=min(min(h,w),int(bh*64/rng.uniform(14,48)))
            if bh>side*.94:continue
            l=int(np.clip(x+bw/2-rng.uniform(.25,.75)*side,0,w-side))
            t=int(np.clip(y+bh/2-rng.uniform(.25,.75)*side,0,h-side))
            frame=cv.resize(img[t:t+side,l:l+side],(64,64),interpolation=cv.INTER_AREA)
            mask,center=labels(frame,(boxes-[l,t,0,0])*64/side)
            if mask.sum()>40 and center.sum():pos.append((frame,mask,center))
        return pos,neg
    positives=[];negatives=[]
    # Spread the samples over event categories, preserving repeatability.
    rng.shuffle(entries)
    with ThreadPoolExecutor(5) as pool:
        for i in range(0,len(entries),384):
            for a,b in pool.map(worker,enumerate(entries[i:i+384],i)):
                positives.extend(a);negatives.extend(b)
            print('WIDER',i,len(positives),len(negatives),flush=True)
            if len(positives)>=7168 and len(negatives)>=10240:break
    x,m,c=zip(*positives[:7168])
    np.savez('wider.npz',images=x,masks=m,centers=c)
    np.save('background.npy',negatives[:10240])
if __name__=='__main__':
    celeba()
    wider()
