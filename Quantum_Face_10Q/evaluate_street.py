from render_street import *
from live_10q import make_predictor
@torch.no_grad()
def evaluate():
    base=make_predictor()
    def raw(images):
        return np.concatenate([base(images[i:i+64])[0] for i in range(0,len(images),64)])
    d=np.load(OUT/'holdout.npz')
    y=d['y']
    old=d['old']
    before=raw([v for x in old for v in options(x)]).reshape(-1,3).mean(1)
    net=load()
    after=score(net,d['images'])
    stats={}
    for name,x in [('baseline',before),('street',after)]:
        stats[name]={k:int(np.sum((y==truth)&((x>=.5)==prediction))) for k,truth,prediction in [('TP',1,1),('TN',0,0),('FP',0,1),('FN',1,0)]}
        print(name,stats[name])
    for k in (0,1):
        data=np.load(DEST/f'cache{k:02}.npz')
        img=data['images']
        def bright(im):
            return np.clip(im.astype(np.int16)+25,0,255).astype(np.uint8)
        s1=raw(data['old'])
        s2=raw(bright(data['old']))
        t1=infer(net,img)
        t2=infer(net,bright(img))
        stats['brightness'+str(k)]=[len(img),int(np.sum((s1>=.5)!=(s2>=.5))),int(np.sum((t1>=.5)!=(t2>=.5)))]
    (DEST/'holdout.json').write_text(json.dumps(stats,indent=2))
    print(stats)
if __name__=='__main__':evaluate()
