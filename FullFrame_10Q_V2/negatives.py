from prepare import root,np,cv,W,H
from concurrent.futures import ThreadPoolExecutor
def extract(item):
    path,b,seed=item
    rng=np.random.default_rng(seed)
    img=cv.imread(str(path))
    if img is None:return
    h,w=img.shape[:2]
    for _ in range(40):
        s=rng.uniform(.2,.8)*min(w/W,h/H)
        ww,hh=int(W*s),int(H*s)
        x,y=rng.integers(w-ww+1),rng.integers(h-hh+1)
        if np.any((b[:,0]<x+ww)&(b[:,1]<y+hh)&(b[:,0]+b[:,2]>x)&(b[:,1]+b[:,3]>y)):continue
        return cv.resize(img[y:y+hh,x:x+ww],(W,H),interpolation=cv.INTER_AREA),path.name

def build(split,n):
    avoid=set(np.load(split+'.npz')['names'])
    entries=[]
    with (root/f'wider_face_split/wider_face_{split}_bbx_gt.txt').open() as f:
        for line in f:
            if '.jpg' not in line:continue
            count=int(next(f))
            b=np.array([list(map(int,next(f).split())) for _ in range(count)])
            path=root/f'WIDER_{split}/images'/line.strip()
            if count and path.name not in avoid: entries.append((path,b,len(entries)+141))
    np.random.default_rng(131).shuffle(entries)
    data=[]
    with ThreadPoolExecutor(5) as pool:
        for item in pool.map(extract,entries[:n+200]):
            if item is not None:data.append(item)
            if len(data)==n:break
    a,b=zip(*data)
    np.savez('bg_'+split+'.npz',images=a,names=b)
    print(split,len(data),flush=True)
if __name__=='__main__':
    build('train',1536)
    build('val',384)
