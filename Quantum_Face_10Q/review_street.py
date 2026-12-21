import cv2,numpy as np,csv
from pathlib import Path
dest=Path('Sydney_v2')
rng=np.random.default_rng(710)
tiles=[]
sample=[]
for m in range(26):
    data=np.load(dest/f'cache{m:02}.npz')
    rows=data['rows']
    img=data['images']
    if not len(rows):continue
    ids=np.unique(rows[:,1])
    for t in rng.choice(ids,min(5,len(ids)),replace=False):
        j=rng.choice(np.where(rows[:,1]==t)[0])
        sample.append((len(sample)+1,int(rows[j,0]),int(t)))
        tile=np.zeros((96,82,3),np.uint8)
        tile[:80,:80]=cv2.resize(img[j],(80,80))
        cv2.putText(tile,str(len(sample)),(20,93),0,.45,(255,255,255),1,cv2.LINE_AA)
        tiles.append(tile)
while len(tiles)%10:tiles.append(np.zeros_like(tile))
cv2.imwrite(str(dest/'review.jpg'),np.vstack([np.hstack(tiles[i:i+10]) for i in range(0,len(tiles),10)]),[1,96])
with (dest/'review.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['sample','frame','track'])
    w.writerows(sample)

