from model import *
torch.manual_seed(341)
rng=np.random.default_rng(341)
dev=gpu()
m=FaceNetV3(dev)
q0=m.q.weights.detach().clone()
print('Scratch parameter count',sum(p.numel() for p in m.parameters()))
ce=np.load('celeba.npz');wi=np.load('wider.npz');bg=np.load('background.npy')
points=ce['points']
x=np.concatenate([ce['images'],wi['images'],bg])
mask=np.concatenate([ce['masks'],wi['masks'],np.zeros((len(bg),64,64),np.uint8)])
heat=np.concatenate([ce['centers'],wi['centers'],np.zeros((len(bg),16,16),np.uint8)])
print('Samples',len(points),len(wi['images']),len(bg))
v=np.load('val.npz')
vx=inputs(v['images'][:128])
truth=v['masks'][:128].astype(bool)
vb=inputs(np.load('bg_val.npz')['images'][:192])
opt=torch.optim.AdamW(m.parameters(),lr=.002,foreach=False)
def focal(logits,y):
    return (F.binary_cross_entropy_with_logits(logits,y,reduction='none')*(logits.sigmoid()-y).abs().square()*(1+2*y)).mean()
@torch.no_grad()
def assess():
    m.eval()
    preds=[]
    for chunk in torch.cat((vx,vb)).split(16):
        a,b,_=m(chunk.to(dev))
        preds.append(fused(a,b)[:,0].numpy())
    val=np.concatenate(preds)
    rows=[]
    for cut in np.arange(.20,.71,.05):
        p=val[:128]>=cut
        bg_rate=float(np.mean(val[128:]>=cut))
        tp=int((p&truth).sum())
        dice=2*tp/int(p.sum()+truth.sum())
        rows.append(dict(cut=round(float(cut),2),dice=dice,bg_rate=bg_rate,score=dice-bg_rate))
    return max(rows,key=lambda r:r['score'])
start=time.time()
best=-1
history=[]
Y,X=np.mgrid[:16,:16].astype(np.float32)*4+2
for epoch,lr in enumerate([.002,.0015,.0008,.00035],1):
    opt.param_groups[0]['lr']=lr
    m.train()
    losses=[]
    order=rng.permutation(len(x))
    for k in range(0,len(x),64):
        ids=order[k:k+64]
        img=inputs(x[ids])
        target=F.avg_pool2d(torch.from_numpy(mask[ids,None]).float(),2)
        centers=torch.from_numpy(heat[ids,None]).float()
        use=np.flatnonzero(ids<len(points))
        pt=points[ids[use]]
        distance=(X-pt[:,:,0,None,None])**2+(Y-pt[:,:,1,None,None])**2
        landmarks=torch.from_numpy(np.exp(-distance/11))
        if rng.random()<.5:
            img,target,centers=img.flip(3),target.flip(3),centers.flip(3)
            landmarks=landmarks[:,[1,0,2,4,3]].flip(3)
        img=(img*torch.empty(len(ids),1,1,1).uniform_(.68,1.2)+torch.empty(len(ids),3,1,1).uniform_(-.09,.09)+torch.empty(len(ids),1,1,1).uniform_(-.28,.23)).clamp(-1,1)
        opt.zero_grad()
        a,b,c=m(img.to(dev))
        p=a.sigmoid()
        dice=1-(2*(p*target).sum()+1)/(p.sum()+target.sum()+1)
        loss=dice+1.5*focal(a,target)+2*focal(b,centers)
        if len(use):
            loss=loss+1.2*focal(c[use],landmarks)
        loss.backward()
        if not k:print(epoch,'q grad',m.q.weights.grad.norm().item())
        opt.step()
        losses.append(loss.item())
        if len(losses)%100==0:print(epoch,len(losses),np.mean(losses[-100:]),round(time.time()-start,1))
    row=assess()
    row.update(epoch=epoch,loss=np.mean(losses),elapsed=time.time()-start,q_delta=(m.q.weights.detach()-q0).norm().item())
    print(row)
    history.append(row)
    if row['score']>best:
        best=row['score']
        torch.save({k:v.cpu() for k,v in m.state_dict().items()},'temp.pt')
        Path('temp.pt').replace('v3.pt')
        Path('settings.json').write_text(json.dumps(row,indent=2))
    Path('history.json').write_text(json.dumps(history,indent=2))
