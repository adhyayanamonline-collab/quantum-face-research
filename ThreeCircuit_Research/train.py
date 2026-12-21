"""Train metric heads on 1,000 identities. Select epochs on a separate 100."""
import json, time, hashlib
import torch
from torch.nn import functional as F
import numpy as np
from circuits import Head, AMD, check, fuse, ROOT, NAMES

DATA=ROOT/'data'
OUT=ROOT/'results'
torch.set_num_threads(2)
SEED=1712
EPOCHS=18

def loss(x):
    # Each group of six photos is a different identity. Optimize each positive
    # against all other identities with a cosine margin, without self-pairs.
    labels=torch.arange(len(x))//6
    same=labels[:,None]==labels[None,:]
    pairs=same & ~torch.eye(len(x),dtype=torch.bool)
    sim=x@x.T
    negatives=torch.logsumexp(sim.masked_fill(same,-torch.inf)*18,dim=1)
    positives=sim[pairs].reshape(len(x),5)
    return F.softplus(negatives[:,None]-18*(positives-.12)).mean()

@torch.no_grad()
def score(model,train,dev):
    model.center.copy_(torch.cat([model.raw(batch) for batch in train[:200].flatten(0,1).split(300)]).mean(0))
    x=dev.flatten(0,1)
    v=fuse(x,model(x)).reshape(100,6,-1)
    gallery=F.normalize(v[:,:3].mean(1))
    scores=v[:,3:].flatten(0,1)@gallery.T
    truth=torch.arange(100).repeat_interleave(3)
    return float(F.cross_entropy(scores*18,truth)),int((scores.argmax(1)==truth).sum())

def fit(kind,train,dev,backend):
    torch.manual_seed(SEED)
    model=Head(kind,backend)
    opt=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=.002),
                           dict(params=[model.offset],lr=.012)],weight_decay=.002)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00015)
    initial=model.offset.detach().clone()
    best=float('inf')
    history=[]
    start=time.monotonic()
    def save(epoch):
        torch.save(dict(kind=kind,weights=model.state_dict(),epoch=epoch,seed=SEED,
                   initial_offset=initial),OUT/(kind+'.pt'))
    print(kind,'params',sum(p.numel() for p in model.parameters()),'initial dev',score(model,train,dev),flush=True)
    for epoch in range(1,EPOCHS+1):
        losses=[]
        grads=[]
        for ids in torch.randperm(len(train)).split(50):
            x=train[ids].flatten(0,1)
            opt.zero_grad(set_to_none=True)
            raw=model.raw(x)
            h=F.normalize(raw-raw.mean(0,keepdim=True))
            objective=loss(h)+loss(fuse(x,h))
            objective.backward()
            grads.append(model.offset.grad.flatten(1).norm(dim=1).tolist())
            torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=3,error_if_nonfinite=True)
            opt.step()
            losses.append(float(objective))
        schedule.step()
        ce,correct=score(model,train,dev)
        changes=(model.offset.detach()-initial).flatten(1).norm(dim=1).tolist()
        assert min(changes)>0 and np.isfinite(ce)
        record=dict(epoch=epoch,loss=np.mean(losses),dev_ce=ce,dev_rank1=correct,
                    delta_l2=changes,grad_l2=np.mean(grads,axis=0).tolist(),seconds=time.monotonic()-start)
        history.append(record)
        print(kind,epoch,'loss %.5f dev_ce %.6f rank1 %d/300 %.1fs'%(record['loss'],ce,correct,record['seconds']),flush=True)
        if ce<best:
            best=ce
            save(epoch)
        (OUT/(kind+'_history.json')).write_text(json.dumps(history,indent=2))

def main():
    backend=AMD()
    device=dict(gpu=backend.device,checks=check(backend),torch=torch.__version__,
                circuits=NAMES,train_ids=1000,dev_ids=100,photos_each=6,epochs=EPOCHS,seed=SEED)
    print(device,flush=True)
    (OUT/'training.json').write_text(json.dumps(device,indent=2))
    with np.load(DATA/'fit.npz') as z:
        assert len(set(z['ids']))==1100
        x=torch.from_numpy(z['x'])
    assert x.shape==(1100,6,128)
    for kind in ['quantum','classical']:
        fit(kind,x[:1000],x[1000:],backend if kind=='quantum' else None)

if __name__=='__main__': main()
