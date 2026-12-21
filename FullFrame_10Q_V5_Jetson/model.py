"""V5 freezes our V4 detector, encoder and decoder. No external detector."""
from pathlib import Path
import sys,json,time
sys.path.insert(0,str(Path(__file__).resolve().parent/'deps'))
import torch, numpy as np
from torch import nn
from torch.nn import functional as F
from circuit import Circuit
torch.set_num_threads(3)

def inputs(x):
    return torch.from_numpy(np.ascontiguousarray(x)).permute(0,3,1,2).float().contiguous()/127.5-1

def gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled Jetson PyTorch required")
    print("CUDA",torch.cuda.get_device_name(0),torch.__version__,flush=True)
    return torch.device("cuda:0")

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
    def features(self,c,d):
        return torch.cat((c.flatten(1),F.avg_pool2d(d,3).flatten(1)),1)
    def segment(self,a,d):
        return self.decoder(torch.cat((a,F.interpolate(d,scale_factor=2)),1))

CLASSES=('non-face','partial','full')

class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.LayerNorm(2112),nn.Linear(2112,96),nn.ReLU(),nn.Dropout(.25),nn.Linear(96,10),nn.Tanh())
        self.q=Circuit(nn.Parameter(torch.rand(3,10,3)*6.283185))
        self.readout=nn.Linear(3,3)
        with torch.no_grad():
            self.readout.weight.copy_(5*torch.eye(3))
            self.readout.bias.zero_()
    def forward(self,x):
        angles=self.project(x)*1.65
        z=torch.cat([self.q(part) for part in angles.split(32)])
        return self.readout(z)

def encoder():
    dev=gpu()
    m=CNN()
    m.load_state_dict(torch.load('cnn.pt',map_location="cpu"))
    return m.to(dev).eval(),dev

def load():
    m,dev=encoder()
    gate=Gate()
    gate.load_state_dict(torch.load('gate5.pt',map_location="cpu"))
    gate.q.prepare()
    return m,gate.to(dev).eval(),dev
