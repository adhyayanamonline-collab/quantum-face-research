"""Held-out recognition benchmark. No decisions are tuned on the test split."""
import json, hashlib
import numpy as np
import torch
from circuits import ROOT, Head, AMD, fuse, NAMES

torch.set_num_threads(2)
DATA=ROOT/'data'
OUT=ROOT/'results'
MARGIN=.05

def load_head(kind,backend=None):
    p=OUT/(kind+'.pt')
    state=torch.load(p,weights_only=True,map_location='cpu')
    model=Head(kind,backend)
    model.load_state_dict(state['weights'])
    model.eval()
    delta=(model.offset.detach()-state['initial_offset']).flatten(1)
    info=dict(epoch=state['epoch'],sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
              parameters=sum(p.numel() for p in model.parameters()),
              offset_changes=delta.norm(dim=1).tolist())
    assert min(info['offset_changes'])>0
    return model,info

def compare(x):
    assert x.shape[:2]==(100,6)
    g=x[:50,:3].mean(1)
    g/=np.linalg.norm(g,axis=1,keepdims=True)
    probes=x[:,3:].reshape(300,-1)
    s=probes@g.T
    best=s.max(1)
    gap=best-np.sort(s,axis=1)[:,-2]
    correct=s[:150].argmax(1)==np.repeat(np.arange(50),3)
    return best,gap,correct

def calibrate(cal):
    best,_,correct=compare(cal)
    bad=np.r_[~correct,np.ones(150,dtype=bool)]
    return max(.4,float(best[bad].max())+.02)

def counts(x,threshold):
    best,gap,correct=compare(x)
    accepted=(best>=threshold)&(gap>=MARGIN)
    ok=correct&accepted[:150]
    wrong=~correct&accepted[:150]
    c=dict(rank1=int(correct.sum()),accepted_correct=int(ok.sum()),
           rejected_known=int((~accepted[:150]).sum()),wrong_name=int(wrong.sum()),
           accepted_unknown=int(accepted[150:].sum()))
    assert c['accepted_correct']+c['rejected_known']+c['wrong_name']==150
    return c,np.stack([correct,ok,accepted[150:]]).astype(int)

def report(cal,test):
    threshold=calibrate(cal)
    folds,bits=zip(*(counts(group,threshold) for group in np.split(test,4)))
    total={k:sum(row[k] for row in folds) for k in folds[0]}
    # Descriptive test-set operating curve, never used to set a deployment threshold.
    # Pool across all panels and keep the same ambiguity margin.
    impostors=[]
    for group in np.split(test,4):
        best,gap,_=compare(group)
        impostors.extend(best[150:][gap[150:]>=MARGIN])
    ordered=sorted(impostors,reverse=True)
    curve={}
    for budget in [0,1,3,6]:
        cutoff=np.nextafter(ordered[budget],np.float32(np.inf))
        entries=[counts(group,cutoff)[0] for group in np.split(test,4)]
        curve[budget]={k:sum(row[k] for row in entries) for k in folds[0]}
        assert curve[budget]['accepted_unknown']<=budget
    return dict(threshold=threshold,calibration=counts(cal,threshold)[0],
                original_panel=folds[0],panels=folds,combined=total,
                descriptive_test_curve_by_unknown_budget=curve),np.concatenate(bits,axis=1)

def paired(bits,base):
    rng=np.random.default_rng(7721)
    out={}
    for key,a,b in zip(['rank1','accepted_correct','accepted_unknown'],bits,base):
        diff=a-b
        clusters=diff.reshape(200,3).mean(1)
        boot=clusters[rng.integers(0,200,size=(10000,200))].mean(1)
        out[key]=dict(only_hybrid=int((diff==1).sum()),only_sface=int((diff==-1).sum()),
                      delta_pp=float(diff.mean()*100),interval95_pp=(100*np.quantile(boot,[.025,.975])).tolist())
    return out

@torch.no_grad()
def main():
    backend=AMD()
    seen=set()
    for name,num in [('fit',1100),('cal',100),('test',400)]:
        with np.load(DATA/(name+'.npz')) as data:
            people=set(data['ids'])
            assert len(people)==num and people.isdisjoint(seen)
            seen.update(people)
            assert len(set(data['images'].ravel()))==num*6
            assert np.allclose(np.linalg.norm(data['x'],axis=-1),1,atol=1e-5)
    with np.load(DATA/'cal.npz') as a, np.load(DATA/'test.npz') as b:
        x=torch.from_numpy(np.concatenate([a['x'],b['x']])).flatten(0,1)
    variants={'sface':x}
    records={}
    for kind in ['quantum','classical']:
        head,info=load_head(kind,backend if kind=='quantum' else None)
        records[kind]=info
        h=torch.cat([head(batch) for batch in x.split(300)])
        variants[kind+'_hybrid']=fuse(x,h)
        variants[kind+'_head_only']=h
        if kind=='quantum':
            head.backend=None
            err=float((head(x[:10])-h[:10]).abs().max())
            assert err<1e-5
            info['reloaded_cpu_gpu_max_abs']=err
            info['learned_angles_rad']=dict(zip(NAMES,head.offset.squeeze(1).tolist()))
    result=dict(train_ids=1000,selection_ids=100,calibration_ids=100,test_ids=400,
                panels=4,known_probes=600,unknown_probes=600,margin=MARGIN,models=records,results={})
    bits={}
    for key,v in variants.items():
        vectors=v.numpy().reshape(500,6,-1)
        metrics,bits[key]=report(vectors[:100],vectors[100:])
        metrics['dimensions']=vectors.shape[-1]
        result['results'][key]=metrics
        print(key,metrics['combined'],'first panel',metrics['original_panel'],flush=True)
    result['paired_quantum_vs_sface']=paired(bits['quantum_hybrid'],bits['sface'])
    print(result['paired_quantum_vs_sface'])
    (OUT/'benchmark.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__': main()
