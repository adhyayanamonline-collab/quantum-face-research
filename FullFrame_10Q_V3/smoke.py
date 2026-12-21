"""Quick pipeline checks on training examples and deliberately empty inputs."""
from live import *
def main():
    v=Segmenter()
    assert not clean(np.zeros((96,128),np.float32),.4).any()
    for width in (128,160,192,256,320):
        f=np.zeros((359,641,3),np.uint8)
        p=v.predict(f,width,.5)
        assert p.shape==f.shape[:2] and np.isfinite(p).all()
        assert preview(f,views(f,p,.5),0,'Test').shape[:2]==(511,641)
        print('Valid shapes',width,p.shape)
    c=np.load('celeba.npz')
    w=np.load('wider.npz')
    rows=[]
    for j in range(6):
        row=[]
        for d in (c,w):
            f=d['images'][j]
            t=d['masks'][j]
            raw=v.predict(f,64,None)
            row.extend([f,views(f,t,.5)[0],views(f,raw,.5)[0]])
        rows.append(np.hstack(row))
    cv.imwrite('training_check.png',np.vstack(rows))
    print('Smoke test complete')
if __name__=='__main__':main()
