import os,sys
from pathlib import Path
source=Path(sys.argv[1]).resolve()
os.chdir(Path(__file__).resolve().parent)
from sample import cv,np,det,box,out
from model import UNet,inputs,torch

@torch.no_grad()
def run():
    cap=cv.VideoCapture(str(source))
    ok,img=cap.read()
    if not ok: raise SystemExit(f"Cannot read {source}")
    fps=cap.get(5)
    if not 0<fps<1000: raise SystemExit("Invalid source frame rate")
    total=int(cap.get(7))
    h,w=img.shape[:2]
    scale=min(1,960/max(w,h))
    size=tuple(max(2,round(i*scale/2)*2) for i in (w,h))
    det.setInputSize(size)
    net=UNet()
    net.load_state_dict(torch.load('amd_hybrid.pt',weights_only=True))
    net.eval()
    dst=out/(source.stem+'_segmented.mp4')
    i=1
    while dst.exists():
        dst=out/f'{source.stem}_segmented_{i}.mp4'
        i+=1
    writer=cv.VideoWriter(str(dst),cv.VideoWriter_fourcc(*'mp4v'),fps,size)
    if not writer.isOpened(): raise SystemExit('Cannot create output')
    print('Saving',dst.resolve())
    n=hits=0
    preview='--no-preview' not in sys.argv[2:]
    title='10Q Segmentation   |   Space: pause/resume   |   Q or Esc: save and stop'
    stopped=False
    try:
        while ok:
            frame=cv.resize(img,size)
            rows=det.detect(frame)[1]
            rects=[] if rows is None else [box(r,*size) for r in rows if r[2]>=14]
            rects=[(x,y,u,v) for x,y,u,v in rects if u>x and v>y]
            if rects:
                crops=inputs([cv.resize(frame[y:v,x:u],(64,64)) for x,y,u,v in rects])
                probs=torch.cat([net(t) for t in crops.split(16)])[:,0].sigmoid().numpy()
                mask=np.zeros(frame.shape[:2],np.uint8)
                for (x,y,u,v),p in zip(rects,probs):
                    mask[y:v,x:u]|=(cv.resize(p,(u-x,v-y))>=.5).astype(np.uint8)
                keep=mask>0
                frame[keep]=frame[keep]*.53+np.array([175,245,15])*.47
                cv.drawContours(frame,cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,(190,255,90),1,cv.LINE_AA)
                hits+=len(rects)
            writer.write(frame)
            n+=1
            if n%100==0: print(n,'/',total)
            if preview:
                cv.imshow(title,frame)
                paused=False
                while True:
                    key=cv.waitKey(40 if paused else 1) & 255
                    try:
                        closed=cv.getWindowProperty(title,cv.WND_PROP_VISIBLE)<1
                    except cv.error:
                        closed=True
                    if closed or key in (27,ord('q'),ord('Q')):
                        stopped=True
                        break
                    if key==32:
                        paused=not paused
                    if not paused:
                        break
                if stopped:
                    break
            ok,img=cap.read()
    finally:
        cap.release()
        writer.release()
        if preview:
            cv.destroyAllWindows()
    print(n,'frames,',hits,'face candidates')
    if stopped:
        print('Stopped. Saved processed frames to',dst.resolve())
    elif total>n: raise SystemExit('Warning: input ended early. Output may be partial.')
if __name__=='__main__': run()
