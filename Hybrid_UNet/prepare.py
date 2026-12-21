import numpy as np, cv2 as cv, json
from pathlib import Path
cv.setNumThreads(1)
rng=np.random.default_rng(77)
det=cv.FaceDetectorYN.create('yunet.onnx','',(320,320),0.82)
def box(row,W,H):
    x,y,w,h=row[:4]
    s=max(w,h)*.71
    a,b=x+w/2,y+h/2
    return max(0,int(a-s)),max(0,int(b-s)),min(W,int(a+s)),min(H,int(b+s))
def prepare():
    root=Path('../Quantum_Face_10Q/Dataset25k/faces')
    pics=[]; masks=[]; names=[]
    for f in rng.permutation(sorted(root.glob('*.jpg'))):
        img=cv.imread(str(f))
        if img is None: continue
        H,W=img.shape[:2]
        det.setInputSize((W,H))
        rows=det.detect(img)[1]
        if rows is None: continue
        r=max(rows,key=lambda x:x[2]*x[3])
        x,y,u,v=box(r,W,H)
        if min(u-x,v-y)<40: continue
        crop=cv.resize(img[y:v,x:u],(64,64))
        a,b,w,h=r[:4]
        center=(round(64*(a+w/2-x)/(u-x)),round(64*(b+h/2-y)/(v-y)))
        axes=(32*w/(u-x),32*h/(v-y))
        label=np.zeros((64,64),np.uint8)
        for scale,k in [(1.16,2),(.95,3),(.65,1)]:
            cv.ellipse(label,center,tuple(round(i*scale) for i in axes),0,0,360,k,-1)
        cv.grabCut(crop,label,None,None,None,2,cv.GC_INIT_WITH_MASK)
        mask=label%2
        if not .14<mask.mean()<.65: continue
        pics.append(crop); masks.append(mask); names.append(f.name)
        if len(pics)%128==0: print(len(pics),flush=True)
        if len(pics)==1536: break
    assert len(pics)>=1024
    np.savez('data.npz',images=pics,masks=masks,names=names)
    cv.imwrite('targets.png',np.vstack([np.hstack([a,cv.cvtColor(b*255,cv.COLOR_GRAY2BGR)]) for a,b in zip(pics[:8],masks[:8])]))
if __name__=='__main__': prepare()


