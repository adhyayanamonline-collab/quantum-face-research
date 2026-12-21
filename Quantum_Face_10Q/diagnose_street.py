from live_10q import *
from pathlib import Path
@torch.no_grad()
def diagnose():
    predict=make_predictor()
    def evaluate(imgs):
        return np.concatenate([predict(imgs[i:i+32])[0] for i in range(0,len(imgs),32)])
    d=np.load('models_street/val.npz')
    y=d['y']
    raw=d['old']
    scores=evaluate(raw)
    for label in (1,0):
        print('WIDER raw',label,len(y[y==label]),np.mean(scores[y==label]>=.5))
    pca,lo,hi=joblib.load(OUTPUT/'pca_detection_roi_10q.pkl')
    a=np.load(OUTPUT/'angles.npz')
    for label in (1,0):
        z=a['train'][a['y_train']==label]
        means=(pca.mean_.mean()+((z/(2*np.pi)*(hi-lo)+lo)@pca.components_.mean(1)))*255
        print('train',label,'means',np.percentile(means,[10,50,90]))
    for path in sorted(Path('Sydney_v2').glob('cache*.npz'))[:3]:
        d=np.load(path)
        rows=d['rows']
        im=d['old']
        bright=im.mean((1,2))
        score=evaluate(im)
        lighter=evaluate(np.clip(im.astype(np.int16)+25,0,255).astype('uint8'))
        darker=evaluate(np.clip(im.astype(np.int16)-25,0,255).astype('uint8'))
        print(path,len(im),'median brightness',np.median(bright),'accept original, +25, -25',*[np.mean(x>=.5) for x in (score,lighter,darker)],'flips +25',np.mean((score>=.5)!=(lighter>=.5)))
        for yes in [0,1]:
            mask=rows[:,6]==yes
            print(yes,'brightness,width',np.median(bright[mask]),np.median(rows[mask,4]))
    print('done')
if __name__=='__main__':diagnose()
