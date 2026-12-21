"""Render paired V1/V2 predictions from identical decoded street frames."""
from live import *
import hashlib

def label(tile,text):
    cv.rectangle(tile,(0,0),(tile.shape[1],32),(26,23,20),-1)
    cv.putText(tile,text,(14,22),cv.FONT_HERSHEY_SIMPLEX,.53,(220,245,236),1,cv.LINE_AA)
    return tile

def run():
    dest=Path('results')
    dest.mkdir(exist_ok=True)
    cut=threshold_value()
    v1,v2=Segmenter('v1'),Segmenter('v2')
    report={}
    preview_rows=[]
    width=256
    for city in ('Sydney','Bangalore','New_Delhi'):
        frames=np.load(city+'.npy',mmap_mode='r')
        assert frames.shape==(120,540,960,3)
        meta=json.loads(Path(city+'.json').read_text())
        out=dest/(city+'.mp4')
        video=cv.VideoWriter(str(out),cv.VideoWriter_fourcc(*'mp4v'),6,(1440,440))
        if not video.isOpened():raise IOError(out)
        areas=[]
        start=time.perf_counter()
        try:
            for i,frame in enumerate(frames):
                if i%24==0:v2.previous=None
                p1=v1.predict(frame,width)
                p2=v2.predict(frame,width,cut)
                a=views(frame,p1,.5)[0]
                b,seg,mask=views(frame,p2,cut)
                areas.append([float((p1>=.5).mean()),float((p2>=cut).mean())])
                def tile(img,title):
                    t=cv.resize(img,(720,404),interpolation=cv.INTER_AREA)
                    return label(cv.copyMakeBorder(t,36,0,0,0,cv.BORDER_CONSTANT,value=(26,23,20)),title)
                left=tile(a,f"V1    /    {city.replace('_',' ')}    /    {meta['ids'][i]/meta['fps']:.1f} s")
                right=tile(b,f"V2    /    Residual attention + 10Q    /    threshold {cut:.2f}")
                video.write(np.hstack((left,right)))
                if i in (0,48):
                    preview_rows.append(np.hstack([cv.resize(t,(320,180),interpolation=cv.INTER_AREA) for t in (frame,a,b)]))
        finally:video.release()
        cap=cv.VideoCapture(str(out))
        count=0
        while cap.read()[0]:count+=1
        cap.release()
        assert count==len(frames)
        report[city]=dict(frames=count,mean_mask_fraction_v1_v2=np.mean(areas,0).tolist(),frames_with_mask_v1_v2=(np.array(areas)>0).sum(0).tolist(),seconds=time.perf_counter()-start)
        print(city,report[city],flush=True)
    head=np.full((36,960,3),23,np.uint8)
    for j,t in enumerate(('Source','V1','V2')):
        cv.putText(head,t,(j*320+18,24),cv.FONT_HERSHEY_SIMPLEX,.59,(221,240,233),1,cv.LINE_AA)
    cv.imwrite(str(dest/'streets.jpg'),np.vstack([head]+preview_rows))
    report['model_sha256']=hashlib.sha256(Path('v2.pt').read_bytes()).hexdigest()
    (dest/'videos.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run()
