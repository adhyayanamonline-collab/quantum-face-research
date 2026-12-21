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
        self.context=nn.Sequential(block(24,32),nn.Conv2d(32,24,1))
        self.to(device)
        self.q=OpenCLLayer(nn.Parameter(torch.rand(3,10,3)*6.283185)) if hybrid else nn.Sequential(nn.Linear(10,7),nn.Tanh(),nn.Linear(7,2),nn.Tanh())
    def forward(self,x):
        a=self.down1(x)
        b=self.down2(F.avg_pool2d(a,2))
        c=self.mid(F.avg_pool2d(b,2))
        c=c+F.interpolate(self.context(F.avg_pool2d(c,2)),scale_factor=2)
        angles=self.encode(F.avg_pool2d(c,8)).cpu().permute(0,2,3,1).reshape(-1,10).tanh()*1.35
        z=torch.cat([self.q(t) for t in angles.split(32)])
        grid=z.view(len(x),x.shape[2]//32,x.shape[3]//32,2).permute(0,3,1,2).contiguous().to(x.device)
        c=c+F.interpolate(self.fuse(grid),scale_factor=8)
        d=self.up2(torch.cat([F.interpolate(c,scale_factor=2),b],1))
        return self.out(self.up1(torch.cat([F.interpolate(d,scale_factor=2),a],1))).cpu()

def inputs(img):
    return torch.from_numpy(np.array(img)).permute(0,3,1,2).float().contiguous()/127.5-1

def load(training=False):
    import torch_directml as dml
    idx=next(i for i in range(dml.device_count()) if 'AMD' in dml.device_name(i))
    device=dml.device(idx)
    print('DirectML',dml.device_name(idx),flush=True)
    model=UNet(device)
    file='amd_hybrid.pt' if training else 'fullframe.pt'
    result=model.load_state_dict(torch.load(file,weights_only=True),strict=not training)
    if training:print(result)
    return model.eval(),device
