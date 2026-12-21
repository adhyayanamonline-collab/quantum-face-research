"""Choose the live operating point only on the validation partitions."""
from live import *
from v2 import metrics, predict

def run():
    m,dev=load()
    val=np.load('val.npz')
    pos=predict(m,dev,inputs(val['images'][:128]))
    truth=val['masks'][:128].astype(bool)
    bg=predict(m,dev,inputs(np.load('bg_val.npz')['images'][:192]))
    choices=[]
    for cut in (.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85):
        a=np.stack([clean(row,cut) for row in pos])
        b=np.stack([clean(row,cut) for row in bg])
        r=metrics(a,truth,cut)
        r.update(cut=cut,bg_fraction=float(np.mean(b>=cut)),bg_hits=int(np.any(b>=cut,axis=(1,2)).sum()))
        choices.append(r)
    best=max(c['dice'] for c in choices)
    candidates=[r for r in choices if r['dice']>=best-.015]
    selected=min(candidates,key=lambda r:(r['bg_fraction'],r['bg_hits'],-r['dice']))
    print('Live validation operating point',selected)
    Path('calibration.json').write_text(json.dumps(dict(selected=selected,choices=choices),indent=2))
if __name__=='__main__':run()
