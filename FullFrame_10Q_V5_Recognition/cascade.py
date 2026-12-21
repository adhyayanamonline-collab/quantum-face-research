"""Sequential V5. No mask decoder work before the binary decision."""
from model import *
import cv2 as cv
cv.setNumThreads(1)

def boxes(heat,w,h,level=.36,factor=9.4):
    # Center targets were ellipses with radius close to face diameter / 13.
    count,labs,stats,_=cv.connectedComponentsWithStats((heat>=level).astype(np.uint8),8)
    result=[]
    for j in range(1,count):
        x,y,bx,by,area=stats[j]
        if area<2:continue
        peak=float(heat[labs==j].max())
        if peak<.44:continue
        size=max(15,round((max(bx,by)-.65)*factor))
        cx,cy=round((x+bx*.5)*4),round((y+by*.5)*4)
        if cx>=w or cy>=h:continue
        result.append((cx-size//2,cy-size//2,size,peak))
    return sorted(result,key=lambda b:-b[3])[:64]

def patch(frame,box):
    x,y,s,_=box
    r=48/s
    return cv.warpAffine(frame,np.float32([[r,0,-x*r],[0,r,-y*r]]),(48,48),borderMode=cv.BORDER_REPLICATE)

class Cascade:
    def __init__(self):
        self.cnn,self.gate,self.dev=load()
        self.decoded=0
        self.cnn.decoder.register_forward_pre_hook(self._count)
        self.last=[]
        self.spec=json.loads(Path("proposals.json").read_text()) if Path("proposals.json").exists() else {}
    def _count(self,module,args):
        self.decoded+=len(args[0])
    @torch.no_grad()
    def propose(self,frame):
        h,w=frame.shape[:2]
        full=cv.copyMakeBorder(frame,0,(-h)%8,0,(-w)%8,cv.BORDER_REPLICATE)
        heat=self.cnn.detect(inputs([full]).to(self.dev)).sigmoid()[0,0].numpy()
        return boxes(heat,w,h,**self.spec)
    @torch.no_grad()
    def verify(self,frame,regions):
        if not regions:return np.empty((0,3)),None,None
        patches=inputs([patch(frame,r) for r in regions]).to(self.dev)
        a,c,d=self.cnn.encode(patches)
        score=self.gate(self.cnn.features(c,d)).softmax(1).numpy()
        return score,a,d
    @torch.no_grad()
    def decode(self,scores,a,d,cut):
        ids=np.flatnonzero((scores.argmax(axis=1)==2)&(scores[:,2]>=cut))
        before=self.decoded
        if not len(ids):return ids,[]
        # Restrict decoder inputs to accepted crops. Slices work on DirectML.
        def gather(x):
            return torch.cat([x[int(i):int(i)+1] for i in ids])
        masks=self.cnn.segment(gather(a),gather(d)).sigmoid()[:,0].numpy()
        assert self.decoded-before==len(ids)
        return ids,masks
    def predict(self,img,width,cut):
        h,w=img.shape[:2]
        ratio=width/max(w,h)
        size=(max(1,round(w*ratio)),max(1,round(h*ratio)))
        small=cv.resize(img,size,interpolation=cv.INTER_AREA)
        regs=self.propose(small)
        scores,a,d=self.verify(small,regs)
        ids,masks=self.decode(scores,a,d,cut)
        self.last=[dict(box=[x,y,s],scores=z.tolist(),label=CLASSES[int(z.argmax())],accepted=bool(i in ids))
                   for i,((x,y,s,_),z) in enumerate(zip(regs,scores))]
        self.accepted=len(ids)
        # Keep separate masks before compositing, so nearby faces stay separate.
        self.regions=[(regs[i],mask) for i,mask in zip(ids,masks)]
        self.input_size=size
        output=np.zeros(size[::-1],np.float32)
        for i,mask in zip(ids,masks):
            x,y,side,_=regs[i]
            left,top=max(0,x),max(0,y)
            right,bottom=min(size[0],x+side),min(size[1],y+side)
            crop=cv.resize(mask,(side,side))[top-y:bottom-y,left-x:right-x]
            dest=output[top:bottom,left:right]
            np.maximum(dest,crop,out=dest)
        return cv.resize(output,(w,h))
