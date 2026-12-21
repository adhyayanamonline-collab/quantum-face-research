from prepare import root,np,cv,W,H
rng=np.random.default_rng(73)
images=[]
entries=[]
with (root/'wider_face_split/wider_face_train_bbx_gt.txt').open() as f:
    for line in f:
        if '.jpg' not in line:continue
        n=int(next(f))
        b=np.array([list(map(int,next(f).split())) for _ in range(n)])
        if n:entries.append((line.strip(),b))
rng.shuffle(entries)
for name,b in entries:
    img=cv.imread(str(root/'WIDER_train/images'/name))
    if img is None:continue
    h,w=img.shape[:2]
    for _ in range(16):
        s=rng.uniform(.24,.73)*min(w/W,h/H)
        ww,hh=int(W*s),int(H*s)
        x,y=rng.integers(w-ww+1),rng.integers(h-hh+1)
        if np.any((b[:,0]<x+ww)&(b[:,1]<y+hh)&(b[:,0]+b[:,2]>x)&(b[:,1]+b[:,3]>y)):continue
        images.append(cv.resize(img[y:y+hh,x:x+ww],(W,H),interpolation=cv.INTER_AREA))
        break
    if len(images)==512:break
np.save('negative.npy',images)
print(len(images))
