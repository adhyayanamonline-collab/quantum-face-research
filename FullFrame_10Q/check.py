from live import *
import json
@torch.no_grad()
def evaluate():
    net=Segmenter()
    d=np.load('val.npz')
    assert not set(d['names']) & set(np.load('train.npz')['names'])
    x=inputs(d['images'][128:])
    truth=d['masks'][128:].astype(bool)
    def predictions():
        return torch.cat([net.model(b.to(net.device)) for b in x.split(8)])[:,0].sigmoid().numpy()
    prob=predictions()
    handle=net.model.q.register_forward_hook(lambda m,args,z:torch.zeros_like(z))
    muted=predictions()
    handle.remove()
    def dice(p):
        a=p>=.5
        return float(2*(a&truth).sum()/(a.sum()+truth.sum()))
    stats=dict(dice=dice(prob),zero_dice=dice(muted),changed_fraction=float(np.mean((prob>=.5)!=(muted>=.5))))
    pred=prob>=.5
    tp=int((pred&truth).sum())
    stats.update(iou=float(tp/(pred|truth).sum()),precision=float(tp/pred.sum()),recall=float(tp/truth.sum()))
    Path('test.json').write_text(json.dumps(stats,indent=2))
    print(stats)
    Path('ablation.json').write_text(json.dumps(stats,indent=2))
    rows=[]
    for i in range(8):
        f=d['images'][128+i]
        a,b,c=views(f,prob[i],.5)
        rows.append(np.hstack((f,a,b,c,cv.cvtColor(truth[i].astype(np.uint8)*255,cv.COLOR_GRAY2BGR))))
    cv.imwrite('validation.png',np.vstack(rows))
    rows=[]
    for name in ('Sydney','Bangalore','New_Delhi'):
        frames=np.load(Path('.')/(name+'.npy'),mmap_mode='r')
        for idx in (0,1):
            frame=frames[idx]
            tiles=[frame]
            for width in (128,256):
                p=net.predict(frame,width)
                tiles.append(views(frame,p,.5)[0])
            rows.append(np.hstack([cv.resize(t,(320,180),interpolation=cv.INTER_AREA) for t in tiles]))
    cv.imwrite('streets.jpg',np.vstack(rows))
if __name__=='__main__':evaluate()
