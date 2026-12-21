"""Train the local quantum circuit on the prepared CelebA-50k corpus on CUDA."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import time

import numpy as np
from sklearn.metrics import accuracy_score,confusion_matrix,roc_auc_score
import torch
from torch_quantum import LocalStateVectorVQC


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch-size',type=int,default=2048)
    args=parser.parse_args()
    if not torch.cuda.is_available(): parser.error('CUDA is required')
    if args.output.exists(): parser.error('Use a new output directory')
    args.output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();history=[]
    torch.manual_seed(42);torch.set_num_threads(2)
    for name in ('angles.npy','preprocess.npz','manifest.jsonl','split.csv'):
        shutil.copy2(args.prepared/name,args.output/name)
    rows=list(csv.DictReader((args.output/'split.csv').open()))
    labels=np.array([int(row['label']) for row in rows])
    ids={name:np.array([i for i,row in enumerate(rows) if row['split']==name]) for name in ('train','calibration','heldout')}
    groups={name:{row['group'] for row in rows if row['split']==name} for name in ids}
    if any(groups[a]&groups[b] for a,b in (('train','calibration'),('train','heldout'),('calibration','heldout'))):
        raise ValueError('Data split overlap')
    state={'epochs':args.epochs,'history':history,'backend':'CUDA local quantum state-vector simulator',
           'device':torch.cuda.get_device_name(0),'train_count':len(ids['train']),
           'calibration_count':len(ids['calibration']),'heldout_count':len(ids['heldout']),
           'face_count':int(labels.sum()),'negative_count':int((labels==0).sum()),'quantum_measurement_head':True}
    def progress(phase,**values):
        state.update(phase=phase,elapsed_s=time.monotonic()-started,**values)
        temp=args.output/'progress.tmp';temp.write_text(json.dumps(state,indent=2));temp.replace(args.output/'progress.json')
        print(json.dumps({'phase':phase,'elapsed_s':state['elapsed_s'],**values}),flush=True)
    progress('Loading prepared CelebA-50k examples on CUDA')
    x=torch.from_numpy(np.load(args.output/'angles.npy')).cuda()
    y=torch.from_numpy(labels).long().cuda()
    model=LocalStateVectorVQC().cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=.01)
    train_ids=torch.tensor(ids['train'],device='cuda')
    class_weights=torch.tensor([1.5,1.0],device='cuda')
    def predict(indices):
        with torch.no_grad():
            batches=[indices[start:start+args.batch_size] for start in range(0,len(indices),args.batch_size)]
            return torch.cat([model(x[torch.tensor(batch,device='cuda')]).exp()[:,1] for batch in batches]).cpu().numpy()
    best,stale=-1,0
    for epoch in range(args.epochs):
        before=time.monotonic();model.train()
        order=train_ids[torch.randperm(len(train_ids),device='cuda')]
        total=torch.zeros((),device='cuda');correct=torch.zeros((),device='cuda',dtype=torch.long)
        for batch in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits=model(x[batch])
            loss=torch.nn.functional.nll_loss(logits,y[batch],weight=class_weights)
            loss.backward();optimizer.step()
            total+=loss.detach()*len(batch)
            correct+=(logits.detach().argmax(1)==y[batch]).sum()
        model.eval();calibration=predict(ids['calibration'])
        auc=float(roc_auc_score(labels[ids['calibration']],calibration))
        if auc>best+1e-4:
            best,stale=auc,0
            temporary=args.output/'weights.tmp.pt';torch.save(model.state_dict(),temporary);temporary.replace(args.output/'weights.pt')
        else: stale+=1
        torch.cuda.synchronize()
        metrics={'epoch':epoch+1,'train_loss':float(total)/len(train_ids),'train_accuracy':float(correct)/len(train_ids),
                 'calibration_auc':auc,'epoch_s':time.monotonic()-before,
                 'cuda_peak_mb':torch.cuda.max_memory_allocated()/1024**2}
        history.append(metrics)
        progress('Training local quantum circuit on CUDA',parameter_device=str(model.weights.device),
                 state_vector_device=str(x.device),**metrics)
        if stale>=5: break
    model.load_state_dict(torch.load(args.output/'weights.pt',map_location='cuda',weights_only=True));model.eval()
    calibration=predict(ids['calibration'])
    threshold=min(1.0,float(np.quantile(calibration[labels[ids['calibration']]==0],.999,method='higher'))+1e-6)
    probabilities=predict(ids['heldout']);predicted=probabilities>=threshold
    evaluation={'accuracy':float(accuracy_score(labels[ids['heldout']],predicted)),
                'roc_auc':float(roc_auc_score(labels[ids['heldout']],probabilities)),
                'confusion_matrix_rows_true_0_1':confusion_matrix(labels[ids['heldout']],predicted,labels=[0,1]).tolist()}
    metadata={'architecture':'torch-vqc8-local-zmean-v3','preprocess':'crop-gray-clahe2-grid8-gamma1.2-resize128-pca32-arctan-v2',
              'layers':4,'features':32,'trainable_parameters':sum(p.numel() for p in model.parameters()),
              'simulator':'PyTorch local quantum state-vector simulation on CUDA',
              'training_device':'cuda:0','gpu_name':torch.cuda.get_device_name(0),
              'face_count':state['face_count'],'negative_count':state['negative_count'],
              'train_count':len(ids['train']),'calibration_count':len(ids['calibration']),'heldout_count':len(ids['heldout']),
              'prepared_source':str(args.prepared.resolve()),'epochs_completed':len(history),'best_calibration_auc':best,
              'threshold':threshold,'threshold_method':'99.9th percentile of calibration negative crop scores',
              'evaluation':evaluation,'elapsed_s':time.monotonic()-started,
              'readout':'Direct mean of eight qubit |1> probabilities; no learned classical classifier head',
              'limitations':'GPU simulation, not quantum hardware. Generated negatives can contain annotation omissions. Crop accuracy is not whole-frame accuracy.'}
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2))
    (args.output/'history.json').write_text(json.dumps(history,indent=2))
    progress('Complete',evaluation=evaluation,threshold=threshold)


if __name__=='__main__': main()
