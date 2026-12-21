from model import *
torch.manual_seed(85)
x=torch.load('features.pt',weights_only=True)
assert x.shape==(20480,432)
y=torch.cat((torch.ones(64),torch.zeros(64))).repeat(160)
q=Gate()
w0=q.q.weights.detach().clone()
opt=torch.optim.Adam([{'params':q.project.parameters(),'lr':.0008},{'params':q.q.parameters(),'lr':.012},{'params':q.readout.parameters(),'lr':.04}],foreach=False)
start=time.time()
history=[]
best=1e9
for epoch in range(1,7):
    q.train()
    losses=[]
    if epoch==5:
        for g in opt.param_groups:g['lr']*=.3
    for ids in torch.randperm(18432).split(128):
        opt.zero_grad()
        logits=q(x[ids])
        loss=F.binary_cross_entropy_with_logits(logits,y[ids])
        loss.backward()
        if not losses:print('VQC gradient',q.q.weights.grad.norm().item())
        opt.step()
        losses.append(loss.item())
    with torch.no_grad():
        q.eval()
        scores=q(x[18432:])
        truth=y[18432:]
        logloss=F.binary_cross_entropy_with_logits(scores,truth).item()
        row=dict(epoch=epoch,loss=np.mean(losses),internal_loss=logloss,internal_accuracy=float(((scores>0)==truth.bool()).float().mean()),positive=float(scores[truth>0].sigmoid().mean()),negative=float(scores[truth==0].sigmoid().mean()),weight_change=(q.q.weights-w0).norm().item(),seconds=time.time()-start)
        print(row)
        history.append(row)
        if logloss<best:
            export(q,'gate.pt')
            best=logloss
        Path('gate_history.json').write_text(json.dumps(history,indent=2))
