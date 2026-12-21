from live_10q import make_predictor, OUTPUT, enhance_image, MotionDetector, match, torch, np, cv2, time
import csv, subprocess as sp, imageio_ffmpeg, json, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque

src = OUTPUT.parent.parent / "Sydney Australia Walking Tour - George Street Evening Rush  4K HDR - Aussie Walker (1080p, h264).mp4"
dest = OUTPUT.parent / "Sydney_10Q"
dest.mkdir(exist_ok=True)
ff = imageio_ffmpeg.get_ffmpeg_exe()
model = OUTPUT/'face_detection_yunet_2023mar.onnx'
size = (640,360)
local = threading.local()
def detect(frame):
    if not hasattr(local,'net'):
        local.net = MotionDetector(model,size,14)
    small = cv2.resize(frame,size)
    return frame, cv2.cvtColor(small,cv2.COLOR_BGR2GRAY),local.net.detect(small)

def info(path):
    cap=cv2.VideoCapture(str(path))
    result=tuple(cap.get(i) for i in (3,4,5,7))
    cap.release()
    return result

def mark(frame,track,label,color):
    x,y,w,h=np.rint(track.box*3).astype(int)
    cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)
    y=max(18,y-5)
    x=min(x,1790)
    cv2.putText(frame,label,(x,y),0,.53,(0,0,0),4,cv2.LINE_AA)
    cv2.putText(frame,label,(x,y),0,.53,color,1,cv2.LINE_AA)

@torch.no_grad()
def main():
    expected=(1920,1080,60,91422)
    assert info(src)[:3]==expected[:3]
    print(src,expected,ff)
    predict=make_predictor()
    cv2.setNumThreads(1)
    tracker=MotionDetector(model,size,14)
    tracks=[]
    pool=ThreadPoolExecutor(3)
    cap=cv2.VideoCapture(str(src))
    tail=None
    total=expected[-1]
    start=time.monotonic()
    parts=[]
    processed=0
    for first in range(0,total,3600):
        end=min(first+3600,total)
        out=dest/f"minute_{first//3600:02}.mp4"
        parts.append(out)
        if out.exists() and info(out)==(*expected[:3],end-first) and out.with_suffix('.csv').exists():
            if end<90000: cap.set(cv2.CAP_PROP_POS_FRAMES,end)
            continue
        if first==90000:
            tail=sp.Popen([ff,'-loglevel','error','-ss','1500','-i',str(dest/'pictures.mp4'),'-an','-frames:v','1422','-fps_mode','passthrough','-pix_fmt','bgr24','-f','rawvideo','pipe:1'],stdout=sp.PIPE)
        tmp=out.with_suffix('.partial.mp4')
        enc=sp.Popen([ff,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','60','-i','pipe:0','-an','-c:v','libx264','-preset','ultrafast','-crf','21','-pix_fmt','yuv420p','-threads','3',str(tmp)],stdin=sp.PIPE)
        pending=deque()
        read=first
        n=accepted=flow=0
        gpu_ms=0.
        with out.with_suffix('.csv').open('w',newline='') as log:
            writer=csv.writer(log)
            writer.writerow(['frame_zero_based','seconds','yunet','accepted','rejected','flow_only','gpu_ms'])
            for i in range(first,end):
                while len(pending)<7 and read<end:
                    if tail:
                        data=tail.stdout.read(1920*1080*3)
                        f=np.frombuffer(bytearray(data),np.uint8).reshape(1080,1920,3)
                        ok=True
                    else:
                        ok,f=cap.read()
                    if not ok: raise RuntimeError(f"Decode failed {read}")
                    pending.append(pool.submit(detect,f))
                    read+=1
                frame,gray,boxes=pending.popleft().result()
                tracker.advance(gray,tracks,i/60)
                active=match(tracks,boxes,i/60)
                ms=0.
                if active:
                    enhanced=enhance_image(frame)
                    crops=[]
                    for t in active:
                        x,y,w,h=np.rint(t.box*3).astype(int)
                        c=enhanced[y:y+h,x:x+w]
                        d=max(1,round(.05*w))
                        crops.extend([c,c[d:-d,d:-d],cv2.flip(c,1)])
                    scores,ms=predict(crops)
                    gpu_ms+=ms
                    for t,v in zip(active,scores.reshape(-1,3)):
                        t.update(v[0],float(v.mean()))
                        mark(frame,t,('Face ' if t.face else 'Reject ')+f'{t.score:.0%}',(95,245,95) if t.face else (30,160,255))
                bridged=[t for t in tracks if t not in active and t.flow and t.face]
                for t in bridged: mark(frame,t,'Flow',(240,210,130))
                yes=sum(int(t.face) for t in active)
                n+=len(active)
                accepted+=yes
                flow+=len(bridged)
                writer.writerow([i,round(i/60,6),len(active),yes,len(active)-yes,len(bridged),round(ms,5)])
                cv2.rectangle(frame,(16,16),(530,57),(28,25,20),-1)
                cv2.putText(frame,f'YuNet {len(active)}   |   10Q accepted {yes}   |   Flow {len(bridged)}',(29,44),0,.73,(240,245,250),2,cv2.LINE_AA)
                enc.stdin.write(memoryview(frame))
                processed+=1
                if i==0 or (i+1)%300==0 or i+1==end:
                    log.flush()
                    print(f'{i+1}/{total} {processed/(time.monotonic()-start):.2f} fps segment candidates={n} accepted={accepted} flow={flow} GPU_ms={gpu_ms:.2f}')
        enc.stdin.close()
        assert enc.wait()==0 and info(tmp)==(*expected[:3],end-first)
        tmp.replace(out)
        print('Verified',out.name)
    cap.release()
    pool.shutdown()
    manifest=dest/'parts.txt'
    manifest.write_text(''.join("file '"+p.name+"'\n" for p in parts))
    final=dest/'Sydney-10Q.mp4'
    temp=dest/'assembling.mp4'
    sp.run([ff,'-loglevel','error','-y','-f','concat','-safe','0','-i',str(manifest),'-i',str(dest/'recovered.mp4'),'-map','0:v','-map','1:a:0','-c','copy','-movflags','+faststart',str(temp)],check=True)
    print('Output',info(temp))
    assert info(temp)==expected
    totals=np.zeros(4,dtype=np.int64)
    with (dest/'frames.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        count=0
        for part in parts:
            with part.with_suffix('.csv').open() as log:
                rows=csv.reader(log)
                header=next(rows)
                if count==0: writer.writerow(header)
                for row in rows:
                    assert int(row[0])==count
                    totals+=np.array(row[2:6],dtype=np.int64)
                    writer.writerow(row)
                    count+=1
    assert count==total
    temp.replace(final)
    summary=dict(zip(header[2:6],totals.tolist()),frames=count)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    print('COMPLETE',summary)
if __name__=='__main__': main()
