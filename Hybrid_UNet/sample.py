import cv2 as cv,numpy as np,time,json
from prepare import det,box,Path
det.setScoreThreshold(.70)
out=Path('results')
out.mkdir(exist_ok=True)

def sample(file,city):
    cap=cv.VideoCapture(str(file))
    count=int(cap.get(7))
    fps=cap.get(5)
    frames=[]; ids=[]; boxes=[]
    for frac in [.05,.18,.32,.48,.61]:
        start=int(count*frac)
        cap.set(1,start)
        for j in range(round(fps*4)):
            if not cap.grab(): break
            if j not in {round(i*fps/6) for i in range(24)}: continue
            ok,img=cap.retrieve()
            if not ok: raise IOError(file)
            img=cv.resize(img,(960,540))
            det.setInputSize((960,540))
            rows=det.detect(img)[1]
            rects=[] if rows is None else [box(r,960,540) for r in rows if r[2]>=14]
            frames.append(img); ids.append(start+j); boxes.append(rects)
        print(city,frac,len(frames),sum(map(len,boxes)),flush=True)
    cap.release()
    np.save(city+'.npy',np.stack(frames))
    Path(city+'_sample.json').write_text(json.dumps(dict(file=file.name,fps=fps,total=count,ids=ids,boxes=boxes)))
if __name__=='__main__':
    import sys
    for city in sys.argv[1:] or ['Sydney','Bangalore','New Delhi']:
        sample(next(Path('..').glob(city+'*.mp4')),city.replace(' ','_'))


