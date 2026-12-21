from sample import out,cv,np,time,json,Path
from model import UNet,inputs,torch
import hashlib

@torch.no_grad()
def render(city,model):
    meta=json.loads(Path(city+'_sample.json').read_text())
    frames=np.load(city+'.npy',mmap_mode='r')
    crops=[cv.resize(img[y:v,x:u],(64,64)) for img,boxes in zip(frames,meta['boxes']) for x,y,u,v in boxes]
    assert crops,city
    X=inputs(crops)
    model(X[:1])
    start=time.perf_counter()
    masks=(torch.cat([model(t) for t in X.split(16)])[:,0].sigmoid().numpy())
    elapsed=time.perf_counter()-start
    dest=str(out/(city+'.mp4'))
    video=cv.VideoWriter(dest,cv.VideoWriter_fourcc(*'mp4v'),6,(960,540))
    assert video.isOpened()
    k=0; best=0; areas=[]; examples=[]
    for i,(frame,boxes) in enumerate(zip(frames,meta['boxes'])):
        img=frame.copy()
        overlay=np.zeros(img.shape[:2],np.uint8)
        for x,y,u,v in boxes:
            p=cv.resize(masks[k],(u-x,v-y))
            overlay[y:v,x:u]|=(p>=.5).astype(np.uint8)
            k+=1
        areas.append(int(overlay.sum()))
        keep=overlay>0
        img[keep]=img[keep]*.53+np.array([175,245,15])*.47
        cv.drawContours(img,cv.findContours(overlay,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,(190,255,90),1,cv.LINE_AA)
        if boxes:
            x,y,u,v=max(boxes,key=lambda r:r[2]-r[0])
            examples.append((u-x,i,np.hstack([cv.resize(a[y:v,x:u],(150,150)) for a in (frame,img,cv.cvtColor(overlay*255,cv.COLOR_GRAY2BGR))])))
        cv.rectangle(img,(12,12),(724,54),(25,24,20),-1)
        cv.putText(img,f"{city.replace('_',' ')}   /   {meta['ids'][i]/meta['fps']:.1f}s   /   10Q U-Net   /   {len(boxes)} crops",(24,40),cv.FONT_HERSHEY_SIMPLEX,.67,(230,245,245),1,cv.LINE_AA)
        if boxes:
            detail=cv.resize(examples[-1][2],(330,110),interpolation=cv.INTER_AREA)
            cv.rectangle(img,(610,390),(948,526),(25,24,20),-1)
            img[412:522,614:944]=detail
            for j,title in enumerate(['Source','Overlay','Mask']):
                cv.putText(img,title,(644+j*110,406),cv.FONT_HERSHEY_SIMPLEX,.43,(230,245,245),1,cv.LINE_AA)
        video.write(img)
    video.release()
    cap=cv.VideoCapture(dest)
    assert sum(1 for _ in iter(lambda:cap.grab(),False))==len(frames)
    cap.release()
    np.savez_compressed(out/(city+'.npz'),masks=(masks>=.5).astype(np.uint8),frames=meta['ids'])
    stats=dict(city=city,frames=len(frames),crops=k,frames_with_mask=sum(a>0 for a in areas),model_crops_per_second=k/elapsed,sha256=hashlib.sha256(Path('amd_hybrid.pt').read_bytes()).hexdigest())
    print(stats,flush=True)
    (out/(city+'.json')).write_text(json.dumps(stats,indent=2))
    return np.vstack([max([e for e in examples if e[1]//24==j],key=lambda e:e[0])[2] for j in sorted(set(e[1]//24 for e in examples))])
if __name__=='__main__':
    m=UNet()
    m.load_state_dict(torch.load('amd_hybrid.pt',weights_only=True))
    m.eval()
    rows=[]
    for city in ['Sydney','Bangalore','New_Delhi']:
        sheet=render(city,m)
        cv.imwrite(str(out/(city+'.png')),sheet)
        rows.append(sheet[:150])
    cv.imwrite(str(out/'preview.png'),np.vstack(rows))



