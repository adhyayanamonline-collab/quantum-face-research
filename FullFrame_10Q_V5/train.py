from model import *
def read(file):
    x,y=torch.load(file+'.pt',weights_only=True)
    return x,y.long()

def measure(p,y,cut):
    pred=p.argmax(1)
    ok=(pred==2)&(p[:,2]>=cut)
    counts=torch.bincount(3*y+pred,minlength=9).reshape(3,3)
    accepted=torch.bincount(y[ok],minlength=3)
    rates=accepted/counts.sum(1)
    return dict(cut=cut,confusion=counts.tolist(),accepted=accepted.tolist(),
        rates=rates.tolist(),precision=float(accepted[2]/accepted.sum().clamp_min(1)),
        accuracy=float((pred==y).float().mean()))

def run():
    torch.manual_seed(325)
    x,y=read('training')
    dx,dy=read('dev')
    print('training',torch.bincount(y))
    gate=Gate()
    initial=gate.q.weights.detach().clone()
    opt=torch.optim.AdamW([{'params':gate.project.parameters(),'lr':.00065},{'params':gate.q.parameters(),'lr':.01},{'params':gate.readout.parameters(),'lr':.025}],weight_decay=.002,foreach=False)
    weights=len(y)/(3*torch.bincount(y).float())
    log=[];start=time.time();best=1e9
    for epoch in range(1,10):
        gate.train()
        if epoch in (5,8):
            for g in opt.param_groups:g['lr']*=.45
        losses=[]
        for ids in torch.randperm(len(y)).split(128):
            opt.zero_grad()
            logits=gate(x[ids])
            loss=F.cross_entropy(logits,y[ids],weight=weights)
            loss.backward()
            if not losses:print('VQC gradient',gate.q.weights.grad.norm().item())
            opt.step()
            losses.append(loss.item())
        with torch.no_grad():
            gate.eval()
            logits=gate(dx)
            val_loss=float(F.cross_entropy(logits,dy,weight=len(dy)/(3*torch.bincount(dy).float())))
            row=dict(epoch=epoch,loss=np.mean(losses),val_loss=val_loss,delta=(gate.q.weights-initial).norm().item(),elapsed=time.time()-start,**measure(logits.softmax(1),dy,.5))
            print(row)
            if val_loss<best:
                best=val_loss
                torch.save(gate.state_dict(),'gate5.pt')
            log.append(row)
            Path('training.json').write_text(json.dumps(log,indent=2))
    calibrate()

def calibrate():
    gate=Gate().eval()
    dx,dy=read('dev')
    with torch.no_grad():
        gate.load_state_dict(torch.load('gate5.pt',weights_only=True))
        p=gate(dx).softmax(1)
        options=[measure(p,dy,i/1000) for i in range(500,1000,5)]
        valid=[r for r in options if r['rates'][0]<=.02 and r['rates'][1]<=.05]
        selected=max(valid,key=lambda r:r['rates'][2]) if valid else options[-1]
        Path('calibration.json').write_text(json.dumps(selected,indent=2))
        print('selected',selected)
        tx,ty=read('test')
        stats=measure(gate(tx).softmax(1),ty,selected['cut'])
        Path('test.json').write_text(json.dumps(stats,indent=2))
        print('test',stats)
if __name__=='__main__':
    calibrate() if '--evaluate' in sys.argv else run()


