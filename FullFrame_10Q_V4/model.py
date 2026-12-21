"""V4 uses the local V3 encoder as initialization. No external detector."""
from pathlib import Path
import sys,json,time
sys.path.insert(0,str(Path(__file__).resolve().parent/'deps'))
import torch, numpy as np
from torch import nn
from torch.nn import functional as F
from gpu10_street import OpenCLLayer
torch.set_num_threads(3)

def inputs(x):
    return torch.from_numpy(np.ascontiguousarray(x)).permute(0,3,1,2).float().contiguous()/127.5-1

def gpu():
    import torch_directml as dml
    idx=next(i for i in range(dml.device_count()) if 'AMD' in dml.device_name(i))
    print('DirectML',dml.device_name(idx),flush=True)
    return dml.device(idx)

def conv(a,b,stride=1,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,stride,padding=k//2,bias=False),nn.BatchNorm2d(b),nn.ReLU())

class Res(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.body=nn.Sequential(conv(n,n),nn.Conv2d(n,n,3,padding=1,bias=False),nn.BatchNorm2d(n))
    def forward(self,x):
        return F.relu(x+self.body(x))


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(conv(3,16,2),conv(16,16))
        self.stage2=nn.Sequential(conv(16,24,2),Res(24))
        self.stage3=nn.Sequential(conv(24,48,2),Res(48),Res(48))
        self.merge=nn.Sequential(conv(72,32),conv(32,24))
        self.center=nn.Conv2d(24,1,1)
        self.decoder=nn.Sequential(conv(40,16),nn.Conv2d(16,1,1))
    def encode(self,x):
        a=self.stem(x)
        b=self.stage2(a)
        c=self.stage3(b)
        d=self.merge(torch.cat((b,F.interpolate(c,scale_factor=2)),1))
        return a,c,d
    def detect(self,x):
        return self.center(self.encode(x)[2]).cpu()
    def features(self,c):
        return F.avg_pool2d(c,2).flatten(1).cpu()
    def segment(self,a,d):
        return self.decoder(torch.cat((a,F.interpolate(d,scale_factor=2)),1)).cpu()

class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.LayerNorm(432),nn.Linear(432,10),nn.Tanh())
        self.q=OpenCLLayer(nn.Parameter(torch.rand(3,10,3)*6.283185))
        self.readout=nn.Linear(2,1)
        with torch.no_grad():
            self.readout.weight.copy_(torch.tensor([[4.,-4.]]))
            self.readout.bias.zero_()
    def forward(self,feats):
        angles=self.project(feats)*1.55
        z=torch.cat([self.q(part) for part in angles.split(32)])
        return self.readout(z).flatten()

def export(module,name):
    torch.save({k:v.detach().cpu() for k,v in module.state_dict().items()},name)

def load():
    dev=gpu()
    m=CNN()
    q=Gate()
    m.load_state_dict(torch.load('cnn.pt',weights_only=True))
    q.load_state_dict(torch.load('gate.pt',weights_only=True))
    return m.to(dev).eval(),q.eval(),dev
