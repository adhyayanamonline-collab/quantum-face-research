"""Second pass mixes background-only samples into training."""
from net import *
torch.manual_seed(19)
m,device=load()
opt=torch.optim.Adam(m.parameters(),lr=.00045,foreach=False)
d=np.load('train.npz')
x=inputs(d['images'])
y=torch.from_numpy(d['masks'][:,None]).float()
negative=inputs(np.load('negative.npy'))
val=np.load('val.npz')
v=inputs(val['images'][:128])
t=torch.from_numpy(val['masks'][:128,None]).bool()
@torch.no_grad()
def score():
    m.eval()
    pred=torch.cat([m(b.to(device)) for b in v.split(8)])>0
    tp=(pred&t).sum().item()
    return dict(dice=2*tp/(pred.sum()+t.sum()).item(),precision=tp/max(1,pred.sum().item()),recall=tp/t.sum().item())
history=[score()]
print(history)
best=0
start=time.time()
for epoch in range(3):
    m.train()
    neg=torch.randperm(len(negative))
    for k,ix in enumerate(torch.randperm(len(x)).split(12)):
        a=torch.cat((x[ix],negative[neg[4*k:4*k+4]]))
        b=torch.cat((y[ix],torch.zeros_like(y[:4])))
        if torch.rand(1)<.5:a,b=a.flip(3),b.flip(3)
        a=(a*torch.empty(len(a),1,1,1).uniform_(.72,1.18)+torch.empty(len(a),1,1,1).uniform_(-.28,.22)).clamp(-1,1)
        opt.zero_grad()
        logits=m(a.to(device))
        p=logits.sigmoid()
        loss=F.binary_cross_entropy_with_logits(logits,b,pos_weight=torch.tensor([1.6]))+1-(2*(p*b).sum()+1)/(p.sum()+b.sum()+1)
        loss.backward()
        opt.step()
    row=score()
    print(epoch+1,row,time.time()-start)
    history.append(row)
    if row['dice']>best:
        best=row['dice']
        torch.save({k:a.cpu() for k,a in m.state_dict().items()},'refined.pt')
    Path('refine.json').write_text(json.dumps(history,indent=2))
