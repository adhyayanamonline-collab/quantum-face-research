"""Scratch multi-task fully convolutional face model. No external detector."""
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

class FaceNetV3(nn.Module):
    def __init__(self,dev):
        super().__init__()
        self.stem=nn.Sequential(conv(3,16,2),conv(16,16))
        self.stage2=nn.Sequential(conv(16,24,2),Res(24))
        self.stage3=nn.Sequential(conv(24,48,2),Res(48),Res(48))
        self.angle=nn.Conv2d(48,10,1)
        self.mix=nn.Conv2d(2,48,1,bias=False)
        self.merge=nn.Sequential(conv(72,32),conv(32,24))
        self.center=nn.Conv2d(24,1,1)
        self.landmarks=nn.Conv2d(24,5,1)
        self.decoder=nn.Sequential(conv(40,16),nn.Conv2d(16,1,1))
        self.to(dev)
        self.q=OpenCLLayer(nn.Parameter(torch.rand(3,10,3)*6.283185))
    def forward(self,x):
        a=self.stem(x)
        b=self.stage2(a)
        c=self.stage3(b)
        z=self.angle(F.avg_pool2d(c,4)).cpu()
        angles=z.permute(0,2,3,1).reshape(-1,10).tanh()*1.35
        values=torch.cat([self.q(g) for g in angles.split(32)])
        grid=values.view(len(x),z.shape[2],z.shape[3],2).permute(0,3,1,2).contiguous().to(x.device)
        c=c+F.interpolate(self.mix(grid),scale_factor=4)
        d=self.merge(torch.cat([b,F.interpolate(c,scale_factor=2)],1))
        mask=self.decoder(torch.cat([a,F.interpolate(d,scale_factor=2)],1))
        return mask.cpu(),self.center(d).cpu(),self.landmarks(d).cpu()

def load():
    dev=gpu()
    model=FaceNetV3(dev)
    model.load_state_dict(torch.load('v3.pt',weights_only=True))
    return model.eval(),dev

def fused(mask,center):
    # A center can support nearby face pixels. Low center confidence suppresses masks.
    support=F.max_pool2d(center.sigmoid(),7,1,3)
    return F.interpolate(mask.sigmoid(),scale_factor=2,mode='bilinear',align_corners=False)*F.interpolate(support,scale_factor=4,mode='bilinear',align_corners=False).sqrt()
