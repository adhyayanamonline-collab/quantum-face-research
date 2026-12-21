"""Optional visibility gate separate from the trained street 10Q classifier."""
from pathlib import Path
import cv2
import torch
from torch import nn
import numpy as np

ROOT=Path(__file__).resolve().parent/'models_street'
WEIGHTS=ROOT/'visibility.pth'

def geometry(row, size):
    # Use the original unclipped box and actual YuNet coordinates.
    x,y,w,h=map(float,row[:4])
    if min(x,y,size[0]-x-w,size[1]-y-h)<.025*h or row[14]<.84:
        return False
    a,b,n,l,r=row[4:14].reshape(5,2)
    sep=float(np.linalg.norm(b-a))
    if not .30*w<=sep<=.72*w or abs(b[1]-a[1])>.45*sep:
        return False
    # Work in the eye-line coordinate system so small head tilts are OK.
    right=(b-a)/sep
    down=np.array([-right[1],right[0]])
    mid=(a+b)*.5
    nose=(n-mid)@right/sep
    mouth=((l+r)*.5-mid)@right/sep
    drop=(n-mid)@down/sep
    gap=((l+r)*.5-n)@down/sep
    return (abs(nose)<.31 and abs(mouth)<.24 and .20<drop<1.05
            and .14<gap<.85 and .41<(r-l)@right/sep<1.36
            and max(l[1],r[1])<y+.94*h and min(a[1],b[1])>y+.09*h)

def network():
    return nn.Sequential(
        nn.Conv2d(1,12,5,padding=2,bias=False),nn.BatchNorm2d(12),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(12,20,3,padding=1,bias=False),nn.BatchNorm2d(20),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(20,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),
        nn.Flatten(),nn.Linear(512,48),nn.ReLU(),nn.Dropout(.25),nn.Linear(48,2))

def normalize(x):
    x=x.float()
    return ((x-x.mean((2,3),keepdim=True))/x.std((2,3),keepdim=True).clamp_min(12)).clamp(-3,3)

def load_visibility():
    net=network()
    net.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True))
    return net.eval()

@torch.no_grad()
def visible_scores(net,crops):
    imgs=np.stack([cv2.resize(cv2.cvtColor(c,cv2.COLOR_BGR2GRAY),(32,32),
                               interpolation=cv2.INTER_AREA) for c in crops])
    x=normalize(torch.from_numpy(imgs)[:,None])
    scores=net(torch.cat([x,x.flip(3)])).softmax(1)[:,1]
    return scores.reshape(2,-1).mean(0).numpy()

def train():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(234)
    rng=np.random.default_rng(234)
    train=np.load(ROOT/'visibility_train.npz')
    val=np.load(ROOT/'visibility_val.npz')
    x,y=train['images'],train['labels']
    vx=normalize(torch.tensor(val['images'])[:,None])
    vy=torch.tensor(val['labels']).long()
    net=network()
    init=torch.load(ROOT/'street10.pth',map_location='cpu',weights_only=True)
    net.load_state_dict({k[8:]:v for k,v in init.items() if k.startswith('encoder.') and int(k.split('.')[1])<12},strict=False)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    best=0
    for epoch in range(1,13):
        net.train()
        if epoch in (8,11):opt.param_groups[0]['lr']*=.35
        ids=rng.permutation(len(y))
        for j in range(0,len(ids),128):
            ix=ids[j:j+128]
            imgs=x[ix].copy()
            labels=y[ix].copy()
            for k,im in enumerate(imgs):
                if rng.random()<.5:im[:]=cv2.flip(im,1)
                if labels[k] and rng.random()<.27:
                    # Cover mouth, eyes, or a side using varying shapes and texture.
                    mode=rng.integers(5)
                    cut=int(rng.integers(13,22))
                    mask=np.zeros((32,32),np.uint8)
                    if mode<2:
                        cv2.fillConvexPoly(mask,np.int32([[0,cut+4],[16,cut],[31,cut+5],[31,31],[0,31]]),1)
                    elif mode==2:mask[6:15,:]=1
                    elif mode==3:mask[:,:rng.integers(12,19)]=1
                    else:mask[:,rng.integers(14,21):]=1
                    patch=x[rng.integers(len(x))] if rng.random()<.45 else np.clip(rng.normal(rng.integers(8,238),6,(32,32)),0,255)
                    im[mask>0]=patch[mask>0]
                    labels[k]=0
                if rng.random()<.3:im[:]=cv2.GaussianBlur(im,(3,3),.8)
            inp=normalize(torch.from_numpy(imgs)[:,None])
            opt.zero_grad()
            loss=nn.functional.cross_entropy(net(inp),torch.tensor(labels).long())
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred=torch.cat([net(b).softmax(1)[:,1] for b in vx.split(128)])
            score=float((pred[vy==1]>.5).float().mean()-(pred[vy==0]>.5).float().mean())
            print(epoch,'separation',round(score,4),'pass at .75',[(int((pred[vy==k]>=.75).sum()),int((vy==k).sum())) for k in [0,1]])
            if score>best:
                best=score
                torch.save(net.state_dict(),WEIGHTS)
if __name__=='__main__':train()
