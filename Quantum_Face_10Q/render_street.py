"""Compare both 10-qubit gates using exactly the same boxes, track IDs and thresholds."""
from street_model import *
from tracking_10q import Track
import csv,subprocess as sp,imageio_ffmpeg,hashlib
from collections import defaultdict
BASE=OUT.parent/'Sydney_10Q'
DEST=OUT.parent/'Sydney_v2'
FF=imageio_ffmpeg.get_ffmpeg_exe()
TOTAL=91422
src=next(OUT.parent.parent.glob('Sydney Australia Walking Tour*1080p, h264*.mp4'))

def options(im):
    d=round(.05*len(im))
    return [im,im[d:-d,d:-d],cv2.flip(im,1)]

def score(model,images):
    return np.concatenate([infer(model,[c for im in images[i:i+64] for c in options(im)]).reshape(-1,3).mean(1)
            for i in range(0,len(images),64)])

def annotate(frame,box,label,color):
    x,y,w,h=box
    cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)
    pos=(min(1800,x),max(18,y-5))
    for ink,thickness in [((12,12,12),4),(color,1)]:
        cv2.putText(frame,label,pos,0,.53,ink,thickness,cv2.LINE_AA)

def check(p,n):
    c=cv2.VideoCapture(str(p))
    ok=tuple(c.get(i) for i in (3,4,5,7))==(1920,1080,60,n)
    c.release()
    return ok

def render():
    model=load()
    digest=hashlib.sha256((OUT/'street10.pth').read_bytes()).hexdigest()
    print('Rendering with',digest)
    ref=np.loadtxt(BASE/'frames.csv',delimiter=',',skiprows=1,usecols=(2,3),dtype=int)
    tracks={}
    cap=cv2.VideoCapture(str(src))
    parts=[]
    totals=np.zeros(7,dtype=np.int64)
    started=time.monotonic()
    processed=0
    csvout=(DEST/'frames.csv').open('w',newline='')
    detout=(DEST/'detections.csv').open('w',newline='')
    wr=csv.writer(csvout)
    dw=csv.writer(detout)
    keys=['yunet','old_accept','new_accept','new_reject','flow','reject_to_accept','accept_to_reject']
    wr.writerow(['frame','seconds',*keys])
    dw.writerow(['frame','track','x','y','w','h','old_accept','old_score','new_accept','new_score'])
    for m in range(26):
        start=3600*m
        stop=min(start+3600,TOTAL)
        cache=DEST/f'cache{m:02}.npz'
        while not cache.exists() or time.time()-cache.stat().st_mtime<3:time.sleep(5)
        data=np.load(cache)
        rows=data['rows']
        images=data['images']
        scores=score(model,images) if len(images) else []
        active=defaultdict(list)
        flows=defaultdict(list)
        for row,v in zip(rows,scores):
            active[int(row[0])].append((row,v))
        for row in data['flow']:flows[row[0]].append(row)
        out=DEST/f'v2_{m:02}.mp4'
        tmp=out.with_suffix('.tmp.mp4')
        parts.append(out)
        skip=out.exists() and check(out,stop-start) and out.with_suffix('.sha256').read_text()==digest
        if not skip:
            if m==25:
                tail=sp.Popen([FF,'-loglevel','error','-ss','1500','-i',str(BASE/'pictures.mp4'),'-an','-frames:v','1422','-fps_mode','passthrough','-pix_fmt','bgr24','-f','rawvideo','pipe:1'],stdout=sp.PIPE)
            elif int(cap.get(1))!=start:cap.set(1,start)
            enc=sp.Popen([FF,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','60','-i','pipe:0','-an','-c:v','libx264','-preset','ultrafast','-crf','22','-pix_fmt','yuv420p','-threads','3',str(tmp)],stdin=sp.PIPE)
        for i in range(start,stop):
            if not skip:
                if m==25:
                    frame=np.frombuffer(bytearray(tail.stdout.read(1920*1080*3)),np.uint8).reshape(1080,1920,3)
                else:
                    ok,frame=cap.read()
                    assert ok,i
            n=len(active[i])
            old=new=up=down=flow=0
            for row,v in active[i]:
                _,tid,x,y,w,h,prev=row[:7].astype(int)
                t=tracks.setdefault(tid,Track(None,None))
                t.update(float(v),float(v))
                yes=int(t.face)
                dw.writerow([i,tid,x,y,w,h,prev,round(row[7],5),yes,round(t.score,5)])
                old+=prev;new+=yes;up+=int(yes>prev);down+=int(yes<prev)
                if not skip:
                    annotate(frame,(x,y,w,h),('Face ' if yes else 'Reject ')+f'{t.score:.0%}',(95,245,95) if yes else (30,160,255))
            for _,tid,x,y,w,h in flows[i]:
                if tracks[tid].face:
                    flow+=1
                    if not skip:annotate(frame,(x,y,w,h),'Flow',(240,210,130))
            assert (n,old)==tuple(ref[i]),(i,n,old,ref[i])
            vals=[n,old,new,n-new,flow,up,down]
            totals+=vals
            wr.writerow([i,round(i/60,6),*vals])
            if not skip:
                cv2.rectangle(frame,(16,16),(678,58),(28,25,20),-1)
                cv2.putText(frame,f'YuNet {n}    |    Old 10Q {old}    |    New 10Q {new}    |    Flow {flow}',(29,44),0,.72,(240,245,250),2,cv2.LINE_AA)
                enc.stdin.write(memoryview(frame))
                processed+=1
            if (i+1)%900==0:print(i+1,totals.tolist(),round(processed/(time.monotonic()-started),2))
        if not skip:
            enc.stdin.close()
            assert enc.wait()==0 and check(tmp,stop-start)
            out.with_suffix('.sha256').write_text(digest)
            tmp.replace(out)
        csvout.flush();detout.flush()
        print('Verified',out.name,totals.tolist())
    cap.release();csvout.close();detout.close()
    assert totals[0]==37106 and totals[1]==19385
    manifest=DEST/'parts.txt'
    manifest.write_text(''.join("file '"+p.name+"'\n" for p in parts))
    tmp=DEST/'assembling.mp4'
    sp.run([FF,'-loglevel','error','-y','-f','concat','-safe','0','-i',str(manifest),'-i',str(BASE/'recovered.mp4'),'-map','0:v','-map','1:a:0','-c','copy',str(tmp)],check=True)
    assert check(tmp,TOTAL)
    tmp.replace(DEST/'Sydney-10Q-v2.mp4')
    summary=dict(zip(keys,totals.tolist()),frames=TOTAL,model_sha256=digest)
    (DEST/'summary.json').write_text(json.dumps(summary,indent=2))
    print('COMPLETE',summary)
if __name__=='__main__':render()

