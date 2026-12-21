"""Live, unsaved webcam segmentation using DirectML and OpenCL."""
import argparse, os, time
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
from model import torch, UNet, inputs, np
import torch_directml as dml
from prepare import cv, det, box

def bottom_panel(frame,mask,boxes):
    # Use the original pixels before tinting the live view.
    width=frame.shape[1]
    side=min(156,width//3-8)
    panel=np.full((side+38,width,3),(23,23,23),np.uint8)
    if not boxes:
        cv.putText(panel,'Waiting for a face',(18,side//2+23),cv.FONT_HERSHEY_SIMPLEX,.57,(200,210,210),1,cv.LINE_AA)
        return panel
    x,y,u,v=max(boxes,key=lambda b:(b[2]-b[0])*(b[3]-b[1]))
    scale=side/max(u-x,v-y)
    size=(max(1,round((u-x)*scale)),max(1,round((v-y)*scale)))
    crop=cv.resize(frame[y:v,x:u],size)
    binary=cv.resize(mask[y:v,x:u]*255,size,interpolation=cv.INTER_NEAREST)
    cutout=cv.bitwise_and(crop,crop,mask=binary)
    for i,(name,tile) in enumerate([('Source',crop),('Segmented face',cutout),('Binary mask',cv.cvtColor(binary,cv.COLOR_GRAY2BGR))]):
        center=(2*i+1)*width//6
        left=center-size[0]//2
        top=30+(side-size[1])//2
        panel[top:top+size[1],left:left+size[0]]=tile
        length=cv.getTextSize(name,cv.FONT_HERSHEY_SIMPLEX,.49,1)[0][0]
        cv.putText(panel,name,(center-length//2,20),cv.FONT_HERSHEY_SIMPLEX,.49,(185,248,200) if i==1 else (220,220,220),1,cv.LINE_AA)
    return panel

@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--frames',type=int,default=0,help='Stop after N frames (default unlimited)')
    args=parser.parse_args()
    i=next((i for i in range(dml.device_count()) if 'AMD' in dml.device_name(i)),None)
    if i is None: raise RuntimeError('No AMD DirectML device found')
    device=dml.device(i)
    print('DirectML:',dml.device_name(i))
    net=UNet(device)
    net.load_state_dict(torch.load('amd_hybrid.pt',weights_only=True))
    net.eval()
    if 'Advanced Micro Devices' not in net.q.gpu.device.vendor and 'AMD' not in net.q.gpu.device.vendor:
        raise RuntimeError('OpenCL selected a non-AMD GPU')
    probe=net(torch.zeros(1,3,64,64).to(device))
    assert probe.shape==(1,1,64,64) and torch.isfinite(probe).all()
    print('Model ready. Opening camera',args.camera)
    det.setScoreThreshold(.80)
    title='AMD 10Q Face Segmentation'
    n=hits=masked=0
    mode=0
    cap=None
    try:
        for backend in (cv.CAP_DSHOW,cv.CAP_MSMF):
            cap=cv.VideoCapture(args.camera,backend)
            cap.set(3,640)
            cap.set(4,480)
            ok,img=cap.read()
            if ok: break
            cap.release()
        if not ok: raise RuntimeError('Camera unavailable. Close other camera apps or try --camera 1')
        print(cap.getBackendName(),img.shape)
        start=last=time.perf_counter()
        fps=0
        while ok:
            frame=cv.flip(img,1)
            h,w=frame.shape[:2]
            det.setInputSize((w,h))
            rows=det.detect(frame)[1]
            boxes=[] if rows is None else [box(r,w,h) for r in rows if r[2]>=16]
            boxes=[(x,y,u,v) for x,y,u,v in boxes if u>x and v>y]
            mask=np.zeros((h,w),np.uint8)
            if boxes:
                crops=inputs([cv.resize(frame[y:v,x:u],(64,64)) for x,y,u,v in boxes])
                probs=torch.cat([net(b.to(device)) for b in crops.split(16)])[:,0].sigmoid().numpy()
                for (x,y,u,v),p in zip(boxes,probs):
                    mask[y:v,x:u]|=(cv.resize(p,(u-x,v-y))>=.5).astype(np.uint8)
                hits+=len(boxes)
                masked+=int(mask.any())
            panel=bottom_panel(frame,mask,boxes)
            if mode==1:
                frame=cv.cvtColor(mask*255,cv.COLOR_GRAY2BGR)
            elif mode==0:
                keep=mask>0
                frame[keep]=frame[keep]*.53+np.array([175,245,15])*.47
                cv.drawContours(frame,cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,(190,255,90),1,cv.LINE_AA)
            n+=1
            now=time.perf_counter()
            fps=.9*fps+.1/max(now-last,.001) if n>1 else 1/max(now-last,.001)
            last=now
            label=('Overlay','Mask','Original')[mode]
            cv.rectangle(frame,(0,0),(w,31),(24,24,24),-1)
            cv.putText(frame,f'AMD 10Q   {fps:.1f} FPS   {label}   |   M view   Q exit',(10,22),cv.FONT_HERSHEY_SIMPLEX,.54,(210,255,220),1,cv.LINE_AA)
            cv.imshow(title,np.vstack((frame,panel)))
            key=cv.waitKey(1)&255
            if key in (27,81,113) or cv.getWindowProperty(title,cv.WND_PROP_VISIBLE)<1: break
            if key in (77,109): mode=(mode+1)%3
            if args.frames and n>=args.frames: break
            ok,img=cap.read()
        print(f'{n} frames, {hits} GPU crops, {masked} frames with masks, {n/(time.perf_counter()-start):.1f} FPS')
        if not ok: raise RuntimeError('Camera disconnected')
    finally:
        if cap is not None: cap.release()
        cv.destroyAllWindows()
if __name__=='__main__': main()
