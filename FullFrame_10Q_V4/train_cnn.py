from model import *
import cv2 as cv
cv.setNumThreads(1)
torch.manual_seed(442)
rng=np.random.default_rng(442)
dev=gpu()
m=CNN()
state=torch.load('v3.pt',weights_only=True)
m.load_state_dict({k:state[k] for k in m.state_dict()})
m=m.to(dev)
a=np.load('celeba.npz')
b=np.load('wider.npz')
bg=np.load('background.npy')
x=np.concatenate([a['images'],b['images'],bg])
y=np.concatenate([a['centers'],b['centers'],np.zeros((len(bg),16,16),np.uint8)])
masks=np.concatenate([a['masks'],b['masks']])
start=time.time()
def augment(x):
    return (x*torch.empty(len(x),1,1,1).uniform_(.78,1.2)+torch.empty(len(x),1,1,1).uniform_(-.24,.24)).clamp(-1,1)
opt=torch.optim.AdamW(m.parameters(),lr=.00022,foreach=False)
order=rng.permutation(len(x))
for k in range(0,len(x),64):
    ids=order[k:k+64]
    img=augment(inputs(x[ids]))
    target=torch.from_numpy(y[ids,None]).float()
    if rng.random()<.5:img,target=img.flip(3),target.flip(3)
    opt.zero_grad()
    logits=m.detect(img.to(dev))
    loss=(F.binary_cross_entropy_with_logits(logits,target,reduction='none')*(logits.sigmoid()-target).square()*(1+2*target)).mean()
    loss.backward()
    opt.step()
    if k%6400==0:print('detector',k,loss.item(),time.time()-start)
m.eval()
export(m,'detector.pt')
print('detector trained',len(x),time.time()-start)
# Construct supervised face crops, with jitter, only from positive targets.
def positive(i):
    n,labels,s,_=cv.connectedComponentsWithStats(masks[i])
    idx=1+s[1:,4].argmax()
    l,t,w,h,_=s[idx]
    side=max(w,h)*rng.uniform(1.18,1.88)
    cx=l+w/2+side*rng.uniform(-.085,.085)
    cy=t+h/2+side*rng.uniform(-.085,.085)
    r=48/side
    transform=np.float32([[r,0,24-cx*r],[0,r,24-cy*r]])
    patch=cv.warpAffine(x[i],transform,(48,48),borderMode=cv.BORDER_REPLICATE)
    mask=cv.warpAffine((labels==idx).astype(np.uint8),transform,(48,48),flags=cv.INTER_NEAREST)
    return patch,mask
crops,labels=map(np.stack,zip(*(positive(i) for i in rng.permutation(len(masks))[:10240])))
def negative(img):
    side=int(rng.integers(20,65))
    l,t=rng.integers(0,65-side,2)
    return cv.resize(img[t:t+side,l:l+side],(48,48))
neg=np.stack([negative(img) for img in bg])
opt=torch.optim.AdamW(m.decoder.parameters(),lr=.001,foreach=False)
m.decoder.train()
features=[]
for k in range(0,len(crops),64):
    img=inputs(np.concatenate([crops[k:k+64],neg[k:k+64]]))
    with torch.no_grad():
        shallow,deep,merged=m.encode(img.to(dev))
        features.append(m.features(deep))
    # Only positive targets reach the segmentation decoder in training.
    target=F.avg_pool2d(torch.tensor(labels[k:k+64,None],dtype=torch.float32),2)
    opt.zero_grad()
    logits=m.segment(shallow[:64],merged[:64])
    p=logits.sigmoid()
    loss=F.binary_cross_entropy_with_logits(logits,target)+1-(2*(p*target).sum()+1)/(p.sum()+target.sum()+1)
    loss.backward()
    opt.step()
    if k%2560==0:print('decoder',k,loss.item(),time.time()-start)
export(m,'cnn.pt')
torch.save(torch.cat(features),'features.pt')
print('decoder trained',len(crops),time.time()-start)
