from net import *
import torch_directml as dml

def residual(ch):
    mod=nn.Sequential(nn.Conv2d(ch,ch,3,padding=1),nn.ReLU(),nn.Conv2d(ch,ch,3,padding=1))
    nn.init.zeros_(mod[-1].weight)
    nn.init.zeros_(mod[-1].bias)
    return mod

class Gate(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.mask=nn.Sequential(nn.Conv2d(n,8,1),nn.ReLU(),nn.Conv2d(8,1,1))
        nn.init.zeros_(self.mask[-1].weight)
        nn.init.zeros_(self.mask[-1].bias)
    def forward(self,c,b):
        up=F.interpolate(c,scale_factor=2)
        weight=2*torch.sigmoid(self.mask(torch.cat([up,b],1)))
        return torch.cat([up,b*weight],1)

class V2(UNet):
    def __init__(self,dev):
        super().__init__(dev)
        self.r2=residual(16).to(dev)
        self.r3=residual(24).to(dev)
        self.g2=Gate(40).to(dev)
        self.g1=Gate(24).to(dev)
    def forward(self,x):
        a=self.down1(x)
        b=self.down2(F.avg_pool2d(a,2))
        b=b+self.r2(b)
        c=self.mid(F.avg_pool2d(b,2))
        c=c+self.r3(c)
        c=c+F.interpolate(self.context(F.avg_pool2d(c,2)),scale_factor=2)
        angles=self.encode(F.avg_pool2d(c,8)).cpu().permute(0,2,3,1).reshape(-1,10).tanh()*1.35
        z=torch.cat([self.q(t) for t in angles.split(32)])
        grid=z.view(len(x),x.shape[2]//32,x.shape[3]//32,2).permute(0,3,1,2).contiguous().to(x.device)
        c=c+F.interpolate(self.fuse(grid),scale_factor=8)
        d=self.up2(self.g2(c,b))
        return self.out(self.up1(self.g1(d,a))).cpu()

def load(which='v2'):
    idx=next(i for i in range(dml.device_count()) if 'AMD' in dml.device_name(i))
    dev=dml.device(idx)
    print('DirectML',dml.device_name(idx))
    m=UNet(dev) if which=='v1' else V2(dev)
    state=m.load_state_dict(torch.load('v2.pt' if which=='v2' else 'fullframe.pt',weights_only=True),strict=which!='init')
    assert not state.unexpected_keys and all(k.startswith(('r2.','r3.','g1.','g2.')) for k in state.missing_keys)
    return m.eval(),dev

@torch.no_grad()
def predict(m,dev,images):
    return torch.cat([m(b.to(dev)) for b in images.split(12)]).sigmoid()[:,0].numpy()

def metrics(prob,truth,cut):
    p=prob>=cut
    tp=int((p&truth).sum())
    return dict(dice=2*tp/max(1,int(p.sum()+truth.sum())),iou=tp/max(1,int((p|truth).sum())),precision=tp/max(1,int(p.sum())),recall=tp/max(1,int(truth.sum())))
