"""Full-frame inference. No proposals, landmarks or face crops."""
import os, argparse, time
from pathlib import Path
import cv2 as cv
os.chdir(Path(__file__).resolve().parent)
from net import torch, inputs, np, load
cv.setNumThreads(1)

class Segmenter:
    def __init__(self):
        self.model,self.device=load()
    @torch.no_grad()
    def predict(self,img,width=128):
        h,w=img.shape[:2]
        # Pad the complete frame to a multiple of 32 for spatial quantum pooling.
        scale=width/max(w,h)
        a,b=max(1,round(w*scale)),max(1,round(h*scale))
        small=cv.resize(img,(a,b),interpolation=cv.INTER_AREA)
        dh,dw=(-b)%32,(-a)%32
        top,left=dh//2,dw//2
        full=cv.copyMakeBorder(small,top,dh-top,left,dw-left,cv.BORDER_REPLICATE)
        prob=self.model(inputs([full]).to(self.device)).sigmoid()[0,0].numpy()
        return cv.resize(prob[top:top+b,left:left+a],(w,h))

def views(frame,prob,threshold):
    mask=(prob>=threshold).astype(np.uint8)*255
    cut=cv.bitwise_and(frame,frame,mask=mask)
    overlay=frame.copy()
    tint=cv.addWeighted(frame,.55,np.full_like(frame,(170,241,28)),.45,0)
    cv.copyTo(tint,mask,overlay)
    cv.drawContours(overlay,cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,(170,255,95),1,cv.LINE_AA)
    return overlay,cut,cv.cvtColor(mask,cv.COLOR_GRAY2BGR)

def preview(frame,images,mode,status):
    w=frame.shape[1]
    th=round(frame.shape[0]/3)
    panel=np.full((th+32,w,3),23,np.uint8)
    for i,(title,tile) in enumerate(zip(('Original','Segmented','Binary mask'),(frame,images[1],images[2]))):
        l,r=i*w//3,(i+1)*w//3
        panel[28:-4,l+2:r-2]=cv.resize(tile,(r-l-4,th),interpolation=cv.INTER_AREA)
        tw=cv.getTextSize(title,cv.FONT_HERSHEY_SIMPLEX,.48,1)[0][0]
        cv.putText(panel,title,((l+r-tw)//2,19),cv.FONT_HERSHEY_SIMPLEX,.48,(200,249,223),1,cv.LINE_AA)
    display=np.vstack((images[mode],panel))
    cv.rectangle(display,(0,0),(w,30),(24,24,24),-1)
    cv.putText(display,status,(10,21),cv.FONT_HERSHEY_SIMPLEX,.49,(205,250,225),1,cv.LINE_AA)
    return display

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--video',type=Path)
    parser.add_argument('--frames',type=int,default=0)
    parser.add_argument('--threshold',type=float,default=.5)
    parser.add_argument('--width',type=int,choices=(128,160,192,256,320),default=128)
    args=parser.parse_args()
    net=Segmenter()
    title='Full-frame 10Q | M view | +/- threshold | Q quit'
    writer=cap=None
    n=mode=0
    coverage=[]
    threshold=args.threshold
    try:
        if args.video:
            cap=cv.VideoCapture(str(args.video))
            ok,img=cap.read()
            if not ok: raise RuntimeError('Cannot open video')
            dst=Path('results')
            dst.mkdir(exist_ok=True)
            path=dst/(args.video.stem+time.strftime('_%Y%m%d_%H%M%S.mp4'))
            size=tuple(max(2,2*round(s*min(1,960/max(img.shape[:2]))/2)) for s in img.shape[1::-1])
            writer=cv.VideoWriter(str(path),cv.VideoWriter_fourcc(*'mp4v'),cap.get(5),size)
            if not writer.isOpened(): raise RuntimeError('Cannot create video')
            print('Saving silent overlay',path)
        else:
            for backend in (cv.CAP_DSHOW,cv.CAP_MSMF):
                cap=cv.VideoCapture(args.camera,backend)
                cap.set(3,640)
                cap.set(4,480)
                ok,img=cap.read()
                if ok: break
                cap.release()
            if not ok: raise RuntimeError('Camera unavailable. Close other camera apps or use --camera 1.')
        print('Capture',cap.getBackendName(),img.shape)
        start=time.perf_counter()
        while ok:
            frame=cv.resize(img,size) if writer else cv.flip(img,1)
            prob=net.predict(frame,args.width)
            images=views(frame,prob,threshold)
            if writer:writer.write(images[0])
            coverage.append(float(np.mean(prob>=threshold)))
            n+=1
            fps=n/(time.perf_counter()-start)
            status=f'AMD 10Q    Full frame    {fps:.1f} FPS    Threshold {threshold:.2f}    M view    Q exit'
            cv.imshow(title,preview(frame,images,mode,status))
            key=cv.waitKey(1)&255
            if key in (27,81,113) or cv.getWindowProperty(title,cv.WND_PROP_VISIBLE)<1: break
            if key in (77,109):mode=(mode+1)%3
            if key in (43,61):threshold=min(.95,threshold+.05)
            if key==45:threshold=max(.05,threshold-.05)
            if args.frames and n>=args.frames:break
            ok,img=cap.read()
        print('Frames',n,'mean predicted area',np.mean(coverage),'FPS',n/(time.perf_counter()-start))
    finally:
        if cap is not None:cap.release()
        if writer is not None:writer.release()
        cv.destroyAllWindows()
if __name__=='__main__':main()
