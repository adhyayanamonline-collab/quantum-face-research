from live import *
import hashlib

def evaluate():
    data=np.load('val.npz'); neg=np.load('bg_val.npz')
    faces=data['images'];gt=data['masks'].astype(bool);bg=neg['images']
    assert len(set(data['names'])|set(neg['names']))==640
    net=Cascade()
    cut=threshold_value()
    rows=[];summary={}
    for name,frames,truth in [('face',faces[128:],gt[128:]),('background',bg[192:],None)]:
        start=net.decoded;counts=[];accepted=[];out=[]
        for i,frame in enumerate(frames):
            p=net.predict(frame,128,cut)
            counts.append(len(net.last));accepted.append(net.accepted);out.append(p>=.5)
            if truth is not None and i<8:
                a,b,c=views(frame,p,.5)
                rows.append(np.hstack([frame,a,b,c,cv.cvtColor(truth[i].astype(np.uint8)*255,cv.COLOR_GRAY2BGR)]))
        assert sum(accepted)==net.decoded-start
        pred=np.stack(out)
        stats=dict(frames=len(frames),proposals=sum(counts),passed=sum(accepted),decoder_inputs=net.decoded-start,proposed_frames=int(np.count_nonzero(counts)),accepted_frames=int(np.count_nonzero(accepted)),mask_frames=int(pred.any((1,2)).sum()),mask_area=float(pred.mean()))
        if truth is not None:
            tp=int((truth&pred).sum())
            stats.update(dice=2*tp/max(1,int(truth.sum()+pred.sum())),iou=tp/max(1,int((truth|pred).sum())),precision=tp/max(1,int(pred.sum())),recall=tp/int(truth.sum()))
        summary[name]=stats
        print(name,stats)
    # Explicit rejection test. No tensors are available to a decoder on this branch.
    start=net.decoded
    ids,_=net.decode(np.array([cut/2,0.]),None,None,cut)
    assert len(ids)==0 and net.decoded==start
    summary['rejection_test']='pass'
    summary['cut']=cut
    summary['hashes']={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ['cnn.pt','gate.pt']}
    Path('v4_metrics.json').write_text(json.dumps(summary,indent=2))
    head=np.full((38,960,3),23,np.uint8)
    for i,s in enumerate(['Source','V4','Cutout','Mask','Auto target']):
        cv.putText(head,s,(i*192+12,25),cv.FONT_HERSHEY_SIMPLEX,.6,(225,246,228),1,cv.LINE_AA)
    cv.imwrite('heldout.png',np.vstack([head,cv.resize(np.vstack(rows),(960,1152))]))
if __name__=='__main__':evaluate()
