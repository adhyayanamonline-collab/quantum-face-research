from street_10q import *
work=dest.parent/'Sydney_v2'
work.mkdir(exist_ok=True)
@torch.no_grad()
def cache():
    predict=make_predictor()
    cv2.setNumThreads(1)
    tracker=MotionDetector(model,size,14)
    tracks=[]
    pool=ThreadPoolExecutor(3)
    cap=cv2.VideoCapture(str(src))
    total=91422
    start=time.monotonic()
    seq=0
    reference=np.loadtxt(dest/'frames.csv',delimiter=',',skiprows=1,usecols=(2,3),dtype=int)
    for first in range(0,total,3600):
        end=min(first+3600,total)
        out=work/f"cache{first//3600:02}.npz"
        if first==90000:
            tail=sp.Popen([ff,'-loglevel','error','-ss','1500','-i',str(dest/'pictures.mp4'),'-an','-frames:v','1422','-fps_mode','passthrough','-pix_fmt','bgr24','-f','rawvideo','pipe:1'],stdout=sp.PIPE)
        pending=deque()
        read=first
        rows=[];flow=[];images=[];old=[];diff=0
        for i in range(first,end):
            while len(pending)<8 and read<end:
                if first==90000:
                    f=np.frombuffer(tail.stdout.read(1920*1080*3),np.uint8).reshape(1080,1920,3)
                else:
                    ok,f=cap.read()
                    assert ok,read
                pending.append(pool.submit(detect,f))
                read+=1
            frame,gray,boxes=pending.popleft().result()
            tracker.advance(gray,tracks,i/60)
            active=match(tracks,boxes,i/60)
            if active:
                enhanced=enhance_image(frame)
                crops=[]
                for t in active:
                    if not hasattr(t,'num'):
                        seq+=1
                        t.num=seq
                    x,y,w,h=np.rint(t.box*3).astype(int)
                    c=enhanced[y:y+h,x:x+w]
                    d=max(1,round(.05*w))
                    crops.extend([c,c[d:-d,d:-d],cv2.flip(c,1)])
                    images.append(cv2.resize(frame[y:y+h,x:x+w],(64,64),interpolation=cv2.INTER_AREA))
                    old.append(cv2.resize(c,(128,128),interpolation=cv2.INTER_AREA))
                scores,ms=predict(crops)
                for t,v in zip(active,scores.reshape(-1,3)):
                    t.update(v[0],float(v.mean()))
                    rows.append([i,t.num,*np.rint(t.box*3),int(t.face),t.score,float(v.mean())])
            diff+=int(tuple(reference[i])!=(len(active),sum(int(t.face) for t in active)))
            for t in tracks:
                if t not in active and t.flow:
                    flow.append([i,t.num,*np.rint(t.box*3)])
            if (i+1)%600==0: print(i+1,len(rows),diff,round((i+1)/(time.monotonic()-start),1))
        np.savez(out,rows=np.array(rows),flow=np.array(flow,dtype=int).reshape(-1,6),images=np.array(images),old=np.array(old))
        print(out.name,len(rows),'differences',diff)
    cap.release()
    pool.shutdown()
if __name__=='__main__': cache()
