from pathlib import Path
import sys,time,json
sys.path.insert(0,'deps')
import torch,numpy as np
from torch import nn
import torch.nn.functional as F
from gpu10_street import OpenCLLayer
torch.set_num_threads(3)

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.ReLU())

class UNet(nn.Module):
    def __init__(self,device='cpu',hybrid=True):
        super().__init__()
        self.down1=block(3,8)
        self.down2=block(8,16)
        self.mid=block(16,24)
        self.encode=nn.Conv2d(24,10,1)
        self.fuse=nn.Conv2d(2,24,1)
        self.up2=block(40,16)
        self.up1=block(24,8)
        self.out=nn.Conv2d(8,1,1)
        self.to(device)
        self.q=OpenCLLayer(nn.Parameter(torch.rand(3,10,3)*6.283185)) if hybrid else nn.Sequential(nn.Linear(10,7),nn.Tanh(),nn.Linear(7,2),nn.Tanh())
    def forward(self,x):
        a=self.down1(x)
        b=self.down2(F.avg_pool2d(a,2))
        c=self.mid(F.avg_pool2d(b,2))
        angles=self.encode(F.avg_pool2d(c,8)).cpu().permute(0,2,3,1).reshape(-1,10).tanh()*1.35
        z=torch.cat([self.q(t) for t in angles.split(32)])
        grid=z.view(len(x),2,2,2).permute(0,3,1,2).contiguous().to(x.device)
        c=c+F.interpolate(self.fuse(grid),scale_factor=8)
        d=self.up2(torch.cat([F.interpolate(c,scale_factor=2),b],1))
        return self.out(self.up1(torch.cat([F.interpolate(d,scale_factor=2),a],1))).cpu()

def inputs(img):
    return torch.from_numpy(np.array(img)).permute(0,3,1,2).float().contiguous()/127.5-1

def train(device,hybrid):
    torch.manual_seed(82)
    data=np.load('data.npz')
    x=inputs(data['images'])
    y=torch.tensor(data['masks'][:,None],dtype=torch.float32)
    model=UNet(device,hybrid)
    initial=next(model.q.parameters()).detach().clone()
    name='hybrid' if hybrid else 'classical'
    if str(device)!='cpu': name='amd_'+name
    opt=torch.optim.Adam(model.parameters(),lr=.003,foreach=False)
    rng=torch.Generator().manual_seed(82)
    history=[]
    start=time.time()
    n=len(x)-256
    @torch.no_grad()
    def evaluate(offset):
        pred=torch.cat([model(t.to(device)) for t in x[offset:offset+128].split(16)])>0
        truth=y[offset:offset+128].bool()
        both=(pred & truth).sum().item()
        return dict(dice=2*both/(pred.sum()+truth.sum()).item(),iou=both/(pred|truth).sum().item(),accuracy=(pred==truth).float().mean().item())
    for epoch in range(1,9):
        losses=[]
        for idx in torch.randperm(n,generator=rng).split(16):
            a,b=x[idx],y[idx]
            if torch.rand(1,generator=rng).item()<.5: a,b=a.flip(3),b.flip(3)
            a=(a*torch.empty(len(a),1,1,1).uniform_(.7,1.2,generator=rng)+torch.empty(len(a),1,1,1).uniform_(-.32,.25,generator=rng)).clamp(-1,1)
            opt.zero_grad()
            logits=model(a.to(device))
            p=logits.sigmoid()
            loss=F.binary_cross_entropy_with_logits(logits,b)+1-(2*(p*b).sum()+1)/(p.sum()+b.sum()+1)
            loss.backward()
            if not losses: print(name,epoch,'branch gradient',next(model.q.parameters()).grad.norm().item(),flush=True)
            opt.step()
            losses.append(loss.item())
        row=dict(epoch=epoch,loss=np.mean(losses),seconds=time.time()-start,branch_delta=(initial-next(model.q.parameters()).detach()).norm().item(),**evaluate(n))
        print(row,flush=True)
        if not history or row['dice']>max(r['dice'] for r in history):
            torch.save({k:v.cpu() for k,v in model.state_dict().items()},name+'.pt')
        history.append(row)
    model.load_state_dict(torch.load(name+'.pt',weights_only=True))
    result=dict(validation=history,test=evaluate(n+128),train=n,device=str(device))
    Path(name+'.json').write_text(json.dumps(result,indent=2))
    print(name,result['test'],flush=True)
if __name__=='__main__':
    if '--cpu-conv' in sys.argv: device='cpu'
    else:
        import torch_directml as dml
        i=next(i for i in range(dml.device_count()) if 'AMD' in dml.device_name(i))
        print(dml.device_name(i))
        device=dml.device(i)
    train(device,True)
    train(device,False)
