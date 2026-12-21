"""Single-person live comparison. References live only in process memory."""
import argparse
import json
import time
import cv2
import numpy as np
import torch
from circuits import AMD, ROOT, fuse
from evaluate import load_head
from prepare import models

WINDOW = 'Three circuits | Live GPU comparison'
WHITE, MUTED, MINT, ORANGE = (247,246,240),(183,171,157),(134,226,76),(22,153,255)
BG=(36,27,21)

class ProfiledGPU(AMD):
    def __init__(self):
        super().__init__()
        self.queue=self.cl.CommandQueue(self.ctx,properties=self.cl.command_queue_properties.PROFILING_ENABLE)
        self.calls=0
        self.kernel_us=0.
        kernel=self.kernel
        def record(*args):
            self.event=kernel(*args)
            return self.event
        self.kernel=record

    def run(self,angles,grad=None):
        out=super().run(angles,grad)
        self.kernel_us=(self.event.profile.end-self.event.profile.start)/1000
        self.calls+=1
        return out

def unit(x):
    n=np.linalg.norm(x)
    if not np.isfinite(n) or n<1e-6:
        raise ValueError('Invalid embedding')
    return x/n

class Session:
    def __init__(self,limits):
        self.limits=limits
        self.reset('Reference')

    def reset(self,name):
        self.name=name
        self.ref=None
        self.samples=[]
        self.last=-100.
        self.streak=0

    def missing(self):
        self.streak=0
        self.samples.clear()

    def step(self,vec,now):
        if self.ref is None:
            if not self.name:
                return 'Press R to register',None
            if now-self.last>1 or any(vec[0]@s[0]<max(.55,self.limits[0]) for s in self.samples):
                self.samples.clear()
            if not self.samples or now-self.last>=.35:
                self.samples.append(vec)
                self.last=now
            if len(self.samples)==3:
                self.ref=[unit(np.mean(col,0)) for col in zip(*self.samples)]
                self.samples.clear()
                return 'Reference ready',None
            return f'Hold still  {len(self.samples)}/3',None
        scores=np.array([a@b for a,b in zip(vec,self.ref)])
        if now-self.last>.7: self.streak=0
        self.last=now
        self.streak=self.streak+1 if scores[0]>=self.limits[0] else 0
        return self.name if self.streak>=3 else ('Checking' if self.streak else 'Unknown'),scores

def text(img,line,xy,color=WHITE,size=.55,weight=1):
    cv2.putText(img,line,xy,cv2.FONT_HERSHEY_SIMPLEX,size,color,weight,cv2.LINE_AA)

def draw(frame,box,status,scores,session,gpu,fps):
    canvas=np.full((540,960,3),BG,np.uint8)
    preview=cv2.flip(frame,1)
    if box is not None:
        x,y,w,h=map(int,box[:4])
        x=640-x-w
        color=MINT if session.streak>=3 else ORANGE
        cv2.rectangle(preview,(x,y),(x+w,y+h),color,2,cv2.LINE_AA)
        tx=max(0,min(x,640-cv2.getTextSize(status,0,.55,2)[0][0]-15))
        ty=max(25,y)
        cv2.rectangle(preview,(tx,ty-25),(tx+cv2.getTextSize(status,0,.55,2)[0][0]+14,ty),color,-1)
        text(preview,status,(tx+6,ty-6),BG,.55,2)
    canvas[:480,:640]=preview
    text(canvas,'LIVE   /   3 CIRCUITS',(662,36),MINT,.62,2)
    text(canvas,'Chain     Ring     Star    |    4Q each',(662,64),MUTED,.45)
    text(canvas,status,(662,112),MINT if session.streak>=3 else ORANGE,.65,2)
    text(canvas,'Cosine similarity      /      cutoff',(662,148),MUTED,.46)
    for i,name in enumerate(['Hybrid   512-D','SFace   128-D','Circuit features   384-D']):
        y=182+i*74
        text(canvas,name,(662,y),WHITE,.51)
        score='  ---' if scores is None else f'{scores[i]:.3f}'
        color=MUTED if scores is None else (MINT if scores[i]>=session.limits[i] else ORANGE)
        text(canvas,score,(662,y+28),color,.61,2)
        text(canvas,f'/    {session.limits[i]:.3f}',(760,y+28),MUTED,.5)
    text(canvas,'OpenCL   '+gpu.ctx.devices[0].name[:24],(662,402),MINT,.51)
    ms='--' if box is None else f'{gpu.kernel_us:.1f}'
    text(canvas,f'Kernel {ms} us    |    {fps:.1f} FPS',(662,430),WHITE,.48)
    text(canvas,'Session only   /   No liveness check',(662,461),MUTED,.44)
    cv2.line(canvas,(0,480),(960,480),(72,59,48))
    text(canvas,'R   Register Me         C   Clear reference         Q   Quit',(22,517),WHITE,.6)
    return canvas

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--camera',type=int,default=0)
    args=p.parse_args()
    gpu=ProfiledGPU()
    head,meta=load_head('quantum',gpu)
    report=json.loads((ROOT/'results/benchmark.json').read_text())
    if report['models']['quantum']['sha256']!=meta['sha256']:
        raise ValueError('Checkpoint changed. Run Benchmark.cmd to recalibrate.')
    limits=np.array([report['results'][key]['threshold'] for key in ('quantum_hybrid','sface','quantum_head_only')])
    session=Session(limits)
    detector,encoder=models()
    detector.setInputSize((320,240))
    print('GPU',gpu.device,'epoch',meta['epoch'],'checkpoint',meta['sha256'][:12],flush=True)
    cap=cv2.VideoCapture(args.camera,cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap=cv2.VideoCapture(args.camera,cv2.CAP_MSMF)
    if not cap.isOpened(): raise RuntimeError('Could not open webcam')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    print('camera',args.camera,cap.getBackendName(),flush=True)
    frames=matches=compared=misses=0
    fps=0.
    started=last=time.monotonic()
    elapsed_gpu=0.
    try:
        cv2.namedWindow(WINDOW,cv2.WINDOW_AUTOSIZE)
        while True:
            ok,frame=cap.read()
            if not ok:
                misses+=1
                session.missing()
                if misses>10: raise RuntimeError('Camera stopped sending frames')
                continue
            misses=0
            frames+=1
            if frame.shape[:2]!=(480,640): frame=cv2.resize(frame,(640,480))
            rows=detector.detect(cv2.resize(frame,(320,240),interpolation=cv2.INTER_AREA))[1]
            row=scores=None
            status='Looking for a face'
            if rows is not None and len(rows)>1:
                status='One person at a time'
            elif rows is not None and len(rows)==1:
                candidate=rows[0].copy()
                candidate[:14]*=2
                x,y,w,h=candidate[:4]
                if w<65 or h<65: status='Move closer'
                elif x<0 or y<0 or x+w>640 or y+h>480: status='Center your face'
                else: row=candidate
            if row is None:
                session.missing()
            else:
                aligned=encoder.alignCrop(frame,row)
                d=unit(encoder.feature(aligned).reshape(128))
                x=torch.from_numpy(d[None])
                h=head(x)
                v=fuse(x,h)[0].numpy()
                elapsed_gpu+=gpu.kernel_us
                if gpu.calls==1:
                    ref,_=load_head('quantum')
                    err=float((ref(x)-h).abs().max())
                    if not np.isfinite(err) or err>1e-5: raise RuntimeError('Live GPU reference check failed')
                    print(f'first live face: 3 x 16 circuit evaluations, 512-D, GPU vs CPU max abs {err:.3g}, kernel {gpu.kernel_us:.1f} us',flush=True)
                status,scores=session.step((v,d,h[0].numpy()),time.monotonic())
                if scores is not None:
                    compared+=1
                    matches+=int(session.streak>=3)
            now=time.monotonic()
            if frames==1 or now-last>=3:
                fps=frames/max(.01,now-started)
                last=now
                print(f'frames={frames} fps={fps:.1f} gpu_face_batches={gpu.calls} avg_kernel_us={elapsed_gpu/max(1,gpu.calls):.2f} compared={compared} green={matches} state={status}',flush=True)
            cv2.imshow(WINDOW,draw(frame,row,status,scores,session,gpu,fps))
            key=cv2.waitKey(1)&255
            if key in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1: break
            if key in (ord('r'),ord('R')): session.reset('Me')
            if key in (ord('c'),ord('C')): session.reset('')
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print('closed, temporary reference discarded',flush=True)

if __name__=='__main__': main()
