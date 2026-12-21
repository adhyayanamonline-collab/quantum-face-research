"""Calibrate on the first split, then evaluate the frozen model on disjoint files."""
from live import *
import hashlib

@torch.no_grad()
def infer(net,x,mask_only=False):
    output=[]
    for batch in inputs(x).split(16):
        a,b,_=net.model(batch.to(net.device))
        prob=torch.nn.functional.interpolate(a.sigmoid(),scale_factor=2,mode="bilinear",align_corners=False) if mask_only else fused(a,b)
        output.append(prob[:,0].numpy())
    return np.concatenate(output)

def metrics(scores,target,neg,cut,filtering=True):
    if filtering:
        scores=np.stack([clean(p,cut) for p in scores])
        neg=np.stack([clean(p,cut) for p in neg])
    p=scores>=cut
    tp=int((p&target).sum())
    fp=int((p&~target).sum())
    fn=int((~p&target).sum())
    return dict(cut=float(cut),dice=2*tp/max(1,2*tp+fp+fn),iou=tp/max(1,tp+fp+fn),
        precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
        background_pixel_rate=float((neg>=cut).mean()),
        background_frames_any=int((neg>=cut).any(axis=(1,2)).sum()))

def main():
    net=Segmenter()
    data=np.load('val.npz');bg=np.load('bg_val.npz')
    names=list(data['names'])+list(bg['names'])
    assert len(names)==len(set(names))==640
    pos=data['images'];truth=data['masks'].astype(bool);neg=bg['images']
    a=infer(net,pos[:128]);b=infer(net,neg[:192])
    choices=[metrics(a,truth[:128],b,i/100) for i in range(15,76,5)]
    best=max(x['dice'] for x in choices)
    selected=min([x for x in choices if x['dice']>=best-.015],key=lambda x:(x['background_frames_any'],x['background_pixel_rate'],-x['dice']))
    Path('calibration.json').write_text(json.dumps(dict(selected=selected,choices=choices),indent=2))
    print('Validation',selected,flush=True)
    cut=selected['cut']
    a=infer(net,pos[128:]);b=infer(net,neg[192:])
    m=metrics(a,truth[128:],b,cut)
    report=dict(checkpoint_sha256=hashlib.sha256(Path('v3.pt').read_bytes()).hexdigest(),
        test_faces=128,test_backgrounds=192,v2=json.loads(Path('V2_evaluation.json').read_text())['v2_filtered'],
        v3=m,unfiltered=metrics(a,truth[128:],b,cut,False))
    raw=infer(net,pos[128:],True)
    raw_bg=infer(net,neg[192:],True)
    report['mask_without_center_at_same_cut']=metrics(raw,truth[128:],raw_bg,cut)
    hook=net.model.q.register_forward_hook(lambda module,args,result:torch.zeros_like(result))
    try:
        muted=infer(net,pos[128:])
        report['muted_dice']=metrics(muted,truth[128:],b,cut)['dice']
    finally:hook.remove()
    Path('evaluation.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)
    tiles=[]
    for i in range(8):
        frame=pos[128+i]
        overlay,seg,mask=views(frame,clean(a[i],cut),cut)
        tiles.append(np.hstack([frame,overlay,seg,mask,cv.cvtColor(truth[128+i].astype(np.uint8)*255,cv.COLOR_GRAY2BGR)]))
    head=np.full((38,960,3),23,np.uint8)
    for i,name in enumerate(['Source','V3','Cutout','Mask','Auto target']):
        cv.putText(head,name,(i*192+12,25),cv.FONT_HERSHEY_SIMPLEX,.6,(220,241,240),1,cv.LINE_AA)
    cv.imwrite('heldout.png',np.vstack((head,cv.resize(np.vstack(tiles),(960,1152)))))
if __name__=='__main__':main()
