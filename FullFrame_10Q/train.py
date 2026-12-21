from net import *
torch.manual_seed(73)
m,device=load(True)
opt=torch.optim.Adam(m.parameters(),lr=.001,foreach=False)
init=m.q.weights.detach().clone()
def dataset(name):
    data=np.load(name+'.npz')
    return inputs(data['images']),torch.from_numpy(data['masks'][:,None]).float()
x,y=dataset('train')
v,t=dataset('val')
print(x.shape,v.shape)
@torch.no_grad()
def score(offset):
    m.eval()
    pred=torch.cat([m(b.to(device)) for b in v[offset:offset+128].split(8)])>0
    gt=t[offset:offset+128].bool()
    tp=(gt&pred).sum().item()
    return dict(dice=2*tp/(gt.sum()+pred.sum()).item(),iou=tp/(gt|pred).sum().item(),precision=tp/max(1,pred.sum().item()),recall=tp/gt.sum().item())
best=-1
start=time.time()
history=[]
print('before',score(0))
for epoch in range(1,9):
    m.train()
    losses=[]
    for ix in torch.randperm(len(x)).split(12):
        a,b=x[ix],y[ix]
        if torch.rand(1)<.5:a,b=a.flip(3),b.flip(3)
        a=(a*torch.empty(len(a),1,1,1).uniform_(.72,1.18)+torch.empty(len(a),1,1,1).uniform_(-.3,.22)).clamp(-1,1)
        opt.zero_grad()
        logits=m(a.to(device))
        p=logits.sigmoid()
        loss=F.binary_cross_entropy_with_logits(logits,b,pos_weight=torch.tensor([1.6]))+1-(2*(p*b).sum()+1)/(p.sum()+b.sum()+1)
        loss.backward()
        if not losses: print('epoch',epoch,'q gradient',m.q.weights.grad.norm().item())
        opt.step()
        losses.append(loss.item())
    row=dict(epoch=epoch,loss=np.mean(losses),elapsed=time.time()-start,q_delta=(init-m.q.weights.detach()).norm().item(),**score(0))
    print(row)
    history.append(row)
    if row['dice']>best:
        best=row['dice']
        torch.save({k:a.cpu() for k,a in m.state_dict().items()},'temp.pt')
        Path('temp.pt').replace('fullframe.pt')
    Path('history.json').write_text(json.dumps(history,indent=2))
m.load_state_dict(torch.load('fullframe.pt',weights_only=True))
test=score(128)
print('test',test)
Path('test.json').write_text(json.dumps(test,indent=2))
