from v2 import *
torch.manual_seed(121)
rng=np.random.default_rng(121)
m,dev=load('init')
initial=m.q.weights.detach().clone()
d=np.load('train.npz')
x=inputs(d['images'])
y=torch.from_numpy(d['masks'][:,None]).float()
val=np.load('val.npz')
vx=inputs(val['images'][:128])
gt=val['masks'][:128].astype(bool)
neg=np.load('bg_train.npz')
backs=inputs(neg['images'])
scores=predict(m,dev,backs)
# Average over the most confidently misclassified 1% of each background.
scores=np.partition(scores.reshape(len(scores),-1),-123,axis=1)[:,-123:].mean(1)
hard=np.argsort(-scores)[:512].copy()
np.savez('mined.npz',names=neg['names'][hard],scores=scores[hard])
print('Mined',len(hard),'from',len(scores),'min and max score',scores[hard].min(),scores.max())
bg=inputs(np.load('bg_val.npz')['images'][:192])
opt=torch.optim.Adam(m.parameters(),lr=.0005,foreach=False)
history=[]
best=-1
start=time.time()
for epoch in range(1,7):
    m.train()
    losses=[]
    if epoch==5:opt.param_groups[0]['lr']=.0002
    ids=rng.permutation(hard)
    for k,ix in enumerate(torch.randperm(len(x)).split(12)):
        a=torch.cat((x[ix],backs[ids[k*4:k*4+4]]))
        b=torch.cat((y[ix],torch.zeros_like(y[:4])))
        if rng.random()<.5:a,b=a.flip(3),b.flip(3)
        a=(a*torch.empty(len(a),1,1,1).uniform_(.75,1.2)+torch.empty(len(a),3,1,1).uniform_(-.08,.08)+torch.empty(len(a),1,1,1).uniform_(-.24,.22)).clamp(-1,1)
        opt.zero_grad()
        logits=m(a.to(dev))
        p=logits.sigmoid()
        ce=F.binary_cross_entropy_with_logits(logits,b,reduction='none')
        focal=(ce*(p-b).abs().square()*(1+b)).mean()
        loss=1-(2*(p*b).sum()+1)/(p.sum()+b.sum()+1)+1.5*focal
        loss.backward()
        if not k: print('epoch',epoch,'VQC gradient',m.q.weights.grad.norm().item())
        opt.step()
        losses.append(loss.item())
    m.eval()
    prob=predict(m,dev,vx)
    false=predict(m,dev,bg)
    choices=[]
    for threshold in [.4,.45,.5,.55,.6,.65,.7,.75,.8]:
        r=metrics(prob,gt,threshold)
        fp=float(np.mean(false>=threshold))
        choices.append(dict(**r,cut=threshold,bg_fraction=fp,score=r['dice']-.6*fp))
    row=max(choices,key=lambda r:r['score'])
    row.update(epoch=epoch,loss=np.mean(losses),seconds=time.time()-start,delta=(initial-m.q.weights.detach()).norm().item())
    print(row)
    history.append(row)
    if row['score']>best:
        best=row['score']
        torch.save({k:v.cpu() for k,v in m.state_dict().items()},'temp.pt')
        Path('temp.pt').replace('v2.pt')
        Path('settings.json').write_text(json.dumps(row,indent=2))
    Path('history.json').write_text(json.dumps(history,indent=2))
