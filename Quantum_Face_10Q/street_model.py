"""Street crop encoder -> ten RX angles -> three variational layers -> two Z readings."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import cv2,numpy as np,torch, time, json
from torch import nn
from pathlib import Path
from gpu10_street import OpenCLLayer
OUT=Path(__file__).resolve().parent/'models_street'
torch.set_num_threads(1)
cv2.setNumThreads(1)

class StreetModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(
            nn.Conv2d(1,12,5,padding=2,bias=False),nn.BatchNorm2d(12),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(12,20,3,padding=1,bias=False),nn.BatchNorm2d(20),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(20,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),
            nn.Flatten(),nn.Linear(512,48),nn.ReLU(),nn.Dropout(.15),nn.Linear(48,10),nn.Tanh())
        self.qlayer=OpenCLLayer(nn.Parameter(torch.rand(3,10,3)*6.283185))
        self.fc=nn.Linear(2,2)
    def forward(self,x):
        x=x.float()
        x=(x-x.mean((2,3),keepdim=True))/x.std((2,3),keepdim=True).clamp_min(12.)
        angles=self.encoder(x.clamp(-3,3))*1.35
        return self.fc(torch.cat([self.qlayer(b) for b in angles.split(32)]))

def tensors(images,aug=False,rng=None):
    arr=[]
    for x in images:
        if x.ndim==3: x=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
        if aug:
            M=cv2.getRotationMatrix2D((31.5,31.5),rng.uniform(-13,13),rng.uniform(.88,1.13))
            M[:,2]+=rng.uniform(-4,4,2)
            x=cv2.warpAffine(x,M,(64,64),borderMode=cv2.BORDER_REFLECT)
            if rng.random()<.5:x=cv2.flip(x,1)
            if rng.random()<.45:
                n=int(rng.integers(13,32))
                x=cv2.resize(x,(n,n),interpolation=cv2.INTER_AREA)
            if rng.random()<.25:x=cv2.GaussianBlur(x,(5,5),1.2)
        arr.append(cv2.resize(x,(32,32),interpolation=cv2.INTER_AREA))
    return torch.from_numpy(np.stack(arr))[:,None]

def load():
    model=StreetModel()
    model.load_state_dict(torch.load(OUT/'street10.pth',map_location='cpu',weights_only=True))
    return model.eval()

@torch.no_grad()
def infer(model,images):
    x=tensors(images)
    return torch.cat([model(b) for b in x.split(128)]).softmax(1)[:,1].numpy()

def train():
    torch.manual_seed(142)
    rng=np.random.default_rng(142)
    train=np.load(OUT/'train.npz')
    val=np.load(OUT/'val.npz')
    x,y=train['images'],train['y']
    vx,vy=val['images'],val['y']
    model=StreetModel()
    print(len(y),len(vy))
    opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':.0015},
                           {'params':model.qlayer.parameters(),'lr':.016},
                           {'params':model.fc.parameters(),'lr':.025}],weight_decay=.001)
    loss_fn=nn.CrossEntropyLoss()
    best=0
    logs=[]
    for epoch in range(1,11):
        if epoch in (7,9):
            for g in opt.param_groups:g['lr']*=.45
        start=time.monotonic()
        model.train()
        correct=0
        ids=rng.permutation(len(x))[:20000]
        for j in range(0,len(ids),96):
            b=ids[j:j+96]
            inp=tensors(x[b],True,rng)
            lab=torch.tensor(y[b],dtype=torch.long)
            opt.zero_grad()
            pred=model(inp)
            loss=loss_fn(pred,lab)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
            correct+=int((pred.argmax(1)==lab).sum())
            if j%4800==0:print(epoch,j,round(correct/(j+len(b)),4),round(time.monotonic()-start,1))
        model.eval()
        score=infer(model,vx)
        acc=float(np.mean((score>=.5)==vy))
        log=dict(epoch=epoch,train=correct/len(ids),validation=acc,recall=float(np.mean(score[vy==1]>=.5)),fpr=float(np.mean(score[vy==0]>=.5)),seconds=time.monotonic()-start)
        print(log)
        logs.append(log)
        if acc>best:
            best=acc
            torch.save(model.state_dict(),OUT/'street10.tmp')
            os.replace(OUT/'street10.tmp',OUT/'street10.pth')
        (OUT/'training.json').write_text(json.dumps(logs,indent=2))
if __name__=='__main__':train()
