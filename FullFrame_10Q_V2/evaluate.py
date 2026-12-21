from live import *
from v2 import metrics,predict

def assess(prob,negative,gt,threshold):
    r=metrics(prob,gt,threshold)
    r['background_pixel_rate']=float(np.mean(negative>=threshold))
    r['background_frames_any']=int(np.any(negative>=threshold,axis=(1,2)).sum())
    return r

def evaluate():
    d=np.load('val.npz')
    neg=np.load('bg_val.npz')
    assert not set(d['names']) & set(neg['names'])
    assert not (set(d['names'])|set(neg['names'])) & (set(np.load('train.npz')['names'])|set(np.load('bg_train.npz')['names']))
    gt=d['masks'][128:].astype(bool)
    frames=d['images'][128:]
    x=inputs(frames)
    bg=inputs(neg['images'][192:])
    report={'positive_windows':len(frames),'background_windows':len(bg)}
    threshold=threshold_value()
    outputs=[]
    for version in ('v1','v2'):
        model,dev=load(version)
        p=predict(model,dev,x)
        b=predict(model,dev,bg)
        report[version+'_at_0.5']=assess(p,b,gt,.5)
        if version=='v1':
            outputs.append((p,.5))
            continue
        report['v2_calibrated']=assess(p,b,gt,threshold)
        pc=np.stack([clean(a,threshold) for a in p])
        bc=np.stack([clean(a,threshold) for a in b])
        report['v2_filtered']=assess(pc,bc,gt,threshold)
        outputs.append((pc,threshold))
        handle=model.q.register_forward_hook(lambda m,args,z:torch.zeros_like(z))
        muted=predict(model,dev,x)
        handle.remove()
        report['muted_dice']=metrics(muted,gt,threshold)['dice']
        report['cut']=threshold
    print(json.dumps(report,indent=2))
    Path('evaluation.json').write_text(json.dumps(report,indent=2))
    rows=[]
    for i in range(8):
        tiles=[frames[i]]+[views(frames[i],a[i],c)[0] for a,c in outputs]+[cv.cvtColor(gt[i].astype(np.uint8)*255,cv.COLOR_GRAY2BGR)]
        rows.append(np.hstack(tiles))
    grid=cv.resize(np.vstack(rows),(768,1152))
    labels=np.full((36,768,3),24,np.uint8)
    for j,t in enumerate(('Source','V1','V2','Auto target')):
        cv.putText(labels,t,(j*192+20,24),cv.FONT_HERSHEY_SIMPLEX,.6,(230,240,240),1,cv.LINE_AA)
    cv.imwrite('comparison.png',np.vstack([labels,grid]))
if __name__=='__main__': evaluate()
