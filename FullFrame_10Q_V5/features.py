from model import *
import cv2 as cv
cv.setNumThreads(1)
rng=np.random.default_rng(50)
m,dev=encoder()
@torch.no_grad()
def encode(x):
    result=[]
    for i in range(0,len(x),128):
        _,c,d=m.encode(inputs(x[i:i+128]).to(dev))
        result.append(m.features(c,d))
    return torch.cat(result)

def cover(img,other):
    # Occlude different parts of the face using an irregular mask or a flat band.
    ans=img.copy()
    mask=np.zeros((48,48),np.uint8)
    mode=rng.integers(4)
    if mode==0:
        cv.rectangle(mask,(0,round(rng.uniform(21,31))),(47,47),255,-1)
    elif mode==1:
        cv.ellipse(mask,(rng.choice([11,36]).item(),23),(int(rng.integers(10,17)),22),int(rng.integers(-30,30)),0,360,255,-1)
    elif mode==2:
        cv.ellipse(mask,(int(rng.integers(18,31)),int(rng.integers(26,34))),(int(rng.integers(10,20)),int(rng.integers(7,15))),int(rng.integers(-35,35)),0,360,255,-1)
    else:
        cv.rectangle(mask,(5,int(rng.integers(10,18))),(42,int(rng.integers(20,25))),255,-1)
    if rng.random()<.55:
        base=img[15:33,14:34].mean((0,1))
        other=np.clip(base*rng.uniform(.65,1.4)+other.astype(float)*.22-20,0,255)
    alpha=cv.GaussianBlur(mask,(5,5),.95)[:,:,None]/255.
    return np.uint8(alpha*other+(1-alpha)*ans)

d=np.load('train.npz')
x,y=d['images'],d['labels']
raw=np.load('background.npy')
bg=np.stack([cv.resize(img,(48,48),interpolation=cv.INTER_AREA) for img in raw])
idx=rng.permutation(np.flatnonzero(y==2))[:4096]
synthetic=np.stack([cover(x[i],bg[j]) for j,i in enumerate(idx)])
frames=np.concatenate([x,synthetic,bg])
labels=np.concatenate([y,np.ones(len(synthetic),int),np.zeros(len(bg),int)])
print('real face classes',np.bincount(y),'augmented',np.bincount(labels))
torch.save((encode(frames),torch.tensor(labels)),'training.pt')
print('training features ready')
for _ in range(300):
    if Path('val.npz').exists():break
    time.sleep(1)
time.sleep(1)
v=np.load('val.npz')
x,y,groups=v['images'],v['labels'],v['groups']
bg=np.stack([cv.resize(img,(48,48),interpolation=cv.INTER_AREA) for img in np.load('bg_val.npz')['images']])
# Quarantine validation faces sharing source files with background windows.
from dataset import root
names=[]
with (root/'wider_raw/wider_face_split/wider_face_val_bbx_gt.txt').open() as f:
    for name in f:
        if '.jpg' not in name:continue
        b=[list(map(int,next(f).split())) for _ in range(int(next(f)))]
        if any(not r[7] and r[2]>=20 and r[3]>=32 and r[4]<2 for r in b):names.append(name.strip())
import zipfile
z=zipfile.ZipFile(root/'downloads/WIDER_val.zip')
names=set(names)
files=[s for s in z.namelist() if s.removeprefix('WIDER_val/images/') in names]
np.random.default_rng(351).shuffle(files)
blocked=set(np.load('bg_val.npz')['names'])
ok=np.array([Path(files[i]).name not in blocked for i in groups])
for dest,part,bgs in [('dev',groups%2==0,bg[:192]),('test',groups%2==1,bg[192:])]:
    select=part&ok
    images=np.concatenate([x[select],bgs])
    labels=np.concatenate([y[select],np.zeros(len(bgs),int)])
    print(dest,np.bincount(labels))
    torch.save((encode(images),torch.tensor(labels)),dest+'.pt')
