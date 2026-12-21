from cascade import *
net=Cascade()
v=np.load('val.npz');bg=np.load('bg_val.npz')['images'][:192]
truth=v['masks'][:128].astype(bool)
x=np.concatenate([v['images'][:128],bg])
@torch.no_grad()
def optimize():
    heats=torch.cat([net.cnn.detect(t.to(net.dev)) for t in inputs(x).split(16)]).sigmoid()[:,0].numpy()
    best=-1;rows=[]
    for level,factor in [(.36,9.4),(.45,8.0),(.5,9.4),(.55,10.0),(.6,10.5),(.65,11),(.7,12)]:
        regs=[(i,box) for i,h in enumerate(heats) for box in boxes(h,128,96,level,factor)]
        patches=inputs([patch(x[i],box) for i,box in regs])
        scores=[];preds=[]
        for chunk in patches.split(48):
            a,c,d=net.cnn.encode(chunk.to(net.dev))
            zz=net.gate(net.cnn.features(c)).sigmoid().numpy()
            ids,masks=net.decode(zz,a,d,.5)
            scores.extend(zz)
            selected=dict(zip(ids,masks))
            preds.extend([selected.get(j) for j in range(len(zz))])
        for cut in [.5,.65,.75,.8,.85,.9,.95]:
            result=np.zeros(x.shape[:3],bool)
            for (i,(l,t,s,_)),z,mask in zip(regs,scores,preds):
                if z<cut or mask is None:continue
                x0,y0=max(0,l),max(0,t)
                x1,y1=min(128,l+s),min(96,t+s)
                result[i,y0:y1,x0:x1]|=cv.resize(mask,(s,s))[y0-t:y1-t,x0-l:x1-l]>=.5
            pos=result[:128]
            dice=2*(pos&truth).sum()/(pos.sum()+truth.sum())
            false=int(result[128:].any(axis=(1,2)).sum())
            score=dice-.001*false
            row=dict(level=level,factor=factor,cut=cut,dice=dice,bg_hits=false,score=score)
            rows.append(row)
            if score>best:best=score;winner=row
        print('validation',level,max(rows[-7:],key=lambda z:z['score']))
    print('winner',winner)
    Path('search.json').write_text(json.dumps(rows,indent=2))
    Path('proposals.json').write_text(json.dumps({k:winner[k] for k in ('level','factor')}))
    Path('calibration.json').write_text(json.dumps(winner,indent=2))
if __name__=='__main__':optimize()
