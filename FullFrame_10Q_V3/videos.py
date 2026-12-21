"""Replay identical raw clips with V2's archived rendering and fresh V3 inference."""
from live import *
import hashlib

def label(tile,text):
    cv.rectangle(tile,(0,0),(tile.shape[1],35),(26,23,20),-1)
    cv.putText(tile,text,(14,24),cv.FONT_HERSHEY_SIMPLEX,.56,(220,245,236),1,cv.LINE_AA)
    return tile

def verify(path,n):
    cap=cv.VideoCapture(str(path))
    count=0
    while cap.read()[0]:count+=1
    cap.release()
    if count!=n:raise IOError(f'{path} only decoded {count}/{n} frames')

def run():
    dest=Path('results')
    dest.mkdir(exist_ok=True)
    net=Segmenter()
    cut=threshold_value()
    report={}
    preview=[]
    for city in ('Sydney','Bangalore','New_Delhi'):
        frames=np.load(city+'.npy',mmap_mode='r')
        assert frames.shape==(120,540,960,3)
        meta=json.loads(Path(city+'.json').read_text())
        prior=cv.VideoCapture('V2_'+city+'.mp4')
        assert prior.isOpened()
        out=dest/(city+'.mp4')
        paired=dest/(city+'_compare.mp4')
        video=cv.VideoWriter(str(out),cv.VideoWriter_fourcc(*'mp4v'),6,(960,540))
        compare=cv.VideoWriter(str(paired),cv.VideoWriter_fourcc(*'mp4v'),6,(1440,440))
        if not video.isOpened() or not compare.isOpened():raise IOError(out)
        areas=[];masks=[]
        start=time.perf_counter()
        try:
            for i,frame in enumerate(frames):
                if i%24==0:net.previous=None
                ok,pair=prior.read()
                assert ok
                old=pair[:,720:].copy()
                prob=net.predict(frame,256,cut)
                overlay,seg,mask=views(frame,prob,cut)
                areas.append(float((prob>=cut).mean()))
                masks.append(np.packbits(mask[:,:,0]>0,axis=1))
                video.write(overlay)
                right=cv.copyMakeBorder(cv.resize(overlay,(720,404),interpolation=cv.INTER_AREA),36,0,0,0,cv.BORDER_CONSTANT)
                label(old,f"V2   /   {city.replace('_',' ')}   /   {meta['ids'][i]/meta['fps']:.1f} s")
                label(right,f"V3   /   CNN + 10Q   /   threshold {cut:.2f}")
                compare.write(np.hstack((old,right)))
                if i in (0,48):
                    preview.append(np.hstack([cv.resize(t,(320,180),interpolation=cv.INTER_AREA) for t in (frame,old[36:],overlay)]))
        finally:
            prior.release()
            video.release()
            compare.release()
        verify(out,len(frames))
        verify(paired,len(frames))
        np.savez_compressed(dest/(city+'_masks.npz'),packed=masks,frame_ids=meta['ids'])
        report[city]=dict(frames=len(frames),mean_mask_fraction=float(np.mean(areas)),frames_with_masks=int(np.count_nonzero(areas)),elapsed=time.perf_counter()-start)
        print(city,report[city],flush=True)
    head=np.full((36,960,3),23,np.uint8)
    for j,t in enumerate(('Source','V2','V3')):
        cv.putText(head,t,(j*320+18,24),cv.FONT_HERSHEY_SIMPLEX,.59,(221,240,233),1,cv.LINE_AA)
    cv.imwrite(str(dest/'streets.jpg'),np.vstack([head]+preview))
    report['model_sha256']=hashlib.sha256(Path('v3.pt').read_bytes()).hexdigest()
    (dest/'videos.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run()
