"""Scalable CelebA-50k training of a CUDA quantum state-vector classifier."""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
import torch

from prepare_wider import annotations, overlaps
from quantum_gate import pixels
from torch_quantum import StateVectorVQC

ARCHITECTURE = 'torch-vqc8-reupload-z1-v2'
PREPROCESS = 'crop-gray-clahe2-grid8-gamma1.2-resize128-pca32-arctan-v2'


def grouped_splits(labels, groups, seed):
    rng=np.random.default_rng(seed)
    partitions=[[],[],[]]
    for label in (0,1):
        unique=np.unique(groups[labels==label]);rng.shuffle(unique)
        if len(unique)<3: raise ValueError('Need three independent source groups per class')
        test_count=max(1,int(np.ceil(len(unique)*0.2)))
        calibration_count=max(1,int(np.ceil((len(unique)-test_count)*0.2)))
        portions=(unique[test_count+calibration_count:],unique[test_count:test_count+calibration_count],unique[:test_count])
        for output,portion in zip(partitions,portions):
            output.extend(np.flatnonzero((labels==label)&np.isin(groups,portion)).tolist())
    return tuple(np.array(part,dtype=int) for part in partitions)


def run(args):
    if not torch.cuda.is_available():
        raise ValueError('CUDA is required; no CPU fallback for this training command')
    if args.output.exists():
        raise ValueError('Use a new output folder')
    if args.epochs < 1 or args.batch_size < 1 or args.pca_samples < 64:
        raise ValueError('Invalid epochs, batch size or PCA sample count')
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2); cv2.setNumThreads(2)
    started, history = time.monotonic(), []
    state = {'epochs': args.epochs, 'history': history, 'backend': 'CUDA quantum state-vector simulator',
             'device': torch.cuda.get_device_name(0), 'quantum_measurement_head': True}
    def progress(phase, **values):
        state.update(phase=phase, elapsed_s=time.monotonic()-started, **values)
        path=args.output/'progress.tmp'
        path.write_text(json.dumps(state, indent=2)); path.replace(args.output/'progress.json')
        printable={k:v for k,v in values.items() if k!='history'}
        if values.get('history'): printable.update(values['history'][-1])
        print(json.dumps({**{k:state[k] for k in ('phase','elapsed_s','device')}, **printable}), flush=True)
    progress('Indexing all CelebA face images')
    identity_bytes = args.identities.read_bytes()
    if hashlib.md5(identity_bytes).hexdigest() != '32bd1bd63d3c78cd57e08160ec5ed1e2':
        raise ValueError('Official CelebA identity checksum mismatch')
    identities=dict(line.split() for line in identity_bytes.decode().splitlines())
    paths=sorted(args.celeba.glob('*.jpg'))
    if len(paths) != 50000 and not args.allow_small_test:
        raise ValueError(f'Expected all 50,000 face images, found {len(paths)}')
    records=[]
    for path in paths:
        if path.name not in identities:
            raise ValueError(f'Missing identity annotation: {path.name}')
        # Aligned CelebA is 178x218. Vary context/offset to resemble scanning windows.
        size=int(rng.integers(116,179))
        x=int(np.clip((178-size)//2+rng.integers(-8,9),0,178-size))
        y=int(np.clip((218-size)//2+rng.integers(-8,9),0,218-size))
        records.append({'source':str(path.resolve()),'box':[x,y,size,size], 'label':1,
                        'group':'celeba-id'+identities[path.name],'flip':bool(rng.integers(2))})
    face_count=len(records)
    progress('Preparing annotation-excluded background crops', face_count=face_count, negative_count=0)
    entries=list(annotations(args.annotations));rng.shuffle(entries)
    with zipfile.ZipFile(args.background_zip) as archive:
        for relative, boxes in entries:
            encoded=archive.read('WIDER_train/images/'+relative)
            image=cv2.imdecode(np.frombuffer(encoded,np.uint8),cv2.IMREAD_COLOR)
            if image is None or min(image.shape[:2]) < 48: continue
            height,width=image.shape[:2]
            group='background-'+hashlib.sha256(encoded).hexdigest()
            candidates=[]
            for _ in range(100):
                size=int(rng.integers(36,min(height,width,256)+1))
                box=(int(rng.integers(width-size+1)),int(rng.integers(height-size+1)),size,size)
                if overlaps(box,boxes) or box in candidates: continue
                candidates.append(box)
                records.append({'member':'WIDER_train/images/'+relative,'box':list(box),'label':0,
                                'group':group,'flip':bool(rng.integers(2))})
                if len(candidates)>=8 or len(records)>=face_count*2: break
            if len(records)>=face_count*2: break
    if len(records)<face_count*2: raise ValueError('Insufficient distinct background crops')
    with (args.output/'manifest.jsonl').open('w') as stream:
        for row in records: stream.write(json.dumps(row)+'\n')
    labels=np.array([r['label'] for r in records]);groups=np.array([r['group'] for r in records])
    train_ids,calibration_ids,test_ids=grouped_splits(labels,groups,args.seed)
    state.update(train_count=len(train_ids),calibration_count=len(calibration_ids),heldout_count=len(test_ids),
                 face_count=face_count,negative_count=face_count)
    for subset in (train_ids,calibration_ids,test_ids):
        if set(labels[subset])!={0,1}: raise ValueError('Each partition needs both classes')
    assert not set(groups[train_ids])&set(groups[calibration_ids])
    assert not set(groups[train_ids])&set(groups[test_ids])
    assert not set(groups[calibration_ids])&set(groups[test_ids])
    archive=zipfile.ZipFile(args.background_zip)
    @lru_cache(maxsize=12)
    def image_at(source,member):
        image=cv2.imdecode(np.frombuffer(archive.read(member),np.uint8),cv2.IMREAD_COLOR) if member else cv2.imread(source)
        if image is None: raise ValueError('Cannot decode training image')
        return image
    def feature(index):
        row=records[int(index)];image=image_at(row.get('source',''),row.get('member',''))
        x,y,w,h=row['box'];crop=image[y:y+h,x:x+w]
        if crop.shape[:2]!=(h,w): raise ValueError('Invalid dataset crop bounds')
        return pixels(cv2.flip(crop,1) if row['flip'] else crop)
    sample_count=min(args.pca_samples,len(train_ids))
    sampled=rng.choice(train_ids,sample_count,replace=False)
    progress('Fitting PCA on a training-only sample',pca_fit_samples=sample_count)
    matrix=np.stack([feature(index) for index in sampled])
    pca=PCA(32,svd_solver='randomized',random_state=args.seed).fit(matrix)
    del matrix
    scales=np.sqrt(np.maximum(pca.explained_variance_,1e-8)).astype(np.float32)
    np.savez_compressed(args.output/'preprocess.npz',mean=pca.mean_,components=pca.components_,scales=scales)
    features=np.empty((len(records),32),np.float32)
    progress('Encoding all face and non-face examples',encoded=0,total_examples=len(records))
    for offset in range(0,len(records),128):
        batch=np.stack([feature(index) for index in range(offset,min(offset+128,len(records)))])
        reduced=(batch-pca.mean_)@pca.components_.T
        features[offset:offset+len(batch)]=2*np.arctan(reduced/scales)
        if offset%2048==0 or offset+len(batch)==len(records):
            progress('Encoding all face and non-face examples',encoded=offset+len(batch),total_examples=len(records))
    archive.close();image_at.cache_clear()
    np.save(args.output/'angles.npy',features)
    split_names=np.full(len(records),'heldout',dtype=object)
    split_names[train_ids]='train';split_names[calibration_ids]='calibration'
    with (args.output/'split.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['index','label','group','split'])
        writer.writerows((i,int(labels[i]),groups[i],split_names[i]) for i in range(len(records)))
    device=torch.device('cuda')
    x=torch.from_numpy(features).to(device);y=torch.from_numpy(labels).long().to(device)
    model=StateVectorVQC(args.layers,32).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=0.003)
    train_tensor=torch.tensor(train_ids,device=device)
    loss_weights=torch.tensor([1.5,1.0],device=device)
    def predict(indices):
        with torch.no_grad():
            return torch.cat([model(x[torch.tensor(part,device=device)]).exp()[:,1] for part in
                              np.array_split(indices,max(1,int(np.ceil(len(indices)/args.batch_size))))]).cpu().numpy()
    best_auc,stale=-1,0
    for epoch in range(args.epochs):
        epoch_start=time.monotonic();model.train()
        order=train_tensor[torch.randperm(len(train_tensor),device=device)]
        total,correct=0.0,0
        for ids in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits=model(x[ids])
            # Concentrate optimization on difficult examples, with extra non-face penalty.
            per_sample=torch.nn.functional.nll_loss(logits,y[ids],weight=loss_weights,reduction='none')
            pt=logits.exp().gather(1,y[ids,None]).squeeze(1)
            loss=((1-pt).square()*per_sample).mean()
            loss.backward();optimizer.step()
            total+=float(loss.detach())*len(ids);correct+=int((logits.detach().argmax(1)==y[ids]).sum())
        model.eval();calibration=predict(calibration_ids)
        auc=float(roc_auc_score(labels[calibration_ids],calibration))
        if auc>best_auc+1e-4:
            best_auc,stale=auc,0
            torch.save(model.state_dict(),args.output/'weights.pt')
        else: stale+=1
        torch.cuda.synchronize()
        history.append({'epoch':epoch+1,'train_loss':total/len(train_ids),'train_accuracy':correct/len(train_ids),
                        'calibration_auc':auc,'epoch_s':time.monotonic()-epoch_start,
                        'cuda_peak_mb':torch.cuda.max_memory_allocated()/1024**2})
        progress('Training quantum circuit on CUDA',epoch=epoch+1,history=history,
                 parameter_device=str(model.weights.device),state_vector_device=str(x.device))
        if stale>=5: break
    model.load_state_dict(torch.load(args.output/'weights.pt',map_location=device,weights_only=True));model.eval()
    calibration=predict(calibration_ids)
    # Window-level threshold is initially conservative. Whole-frame calibration follows separately.
    threshold=min(1.0,float(np.quantile(calibration[labels[calibration_ids]==0],0.999,method='higher'))+1e-6)
    probabilities=predict(test_ids);predicted=probabilities>=threshold
    evaluation={'accuracy':float(accuracy_score(labels[test_ids],predicted)),
                'roc_auc':float(roc_auc_score(labels[test_ids],probabilities)),
                'confusion_matrix_rows_true_0_1':confusion_matrix(labels[test_ids],predicted,labels=[0,1]).tolist()}
    metadata={'architecture':ARCHITECTURE,'preprocess':PREPROCESS,'layers':args.layers,'features':32,
              'simulator':'PyTorch differentiable state vector on CUDA','training_device':str(device),
              'gpu_name':torch.cuda.get_device_name(0),'face_count':face_count,'negative_count':face_count,
              'train_count':len(train_ids),'calibration_count':len(calibration_ids),'heldout_count':len(test_ids),
              'pca_fit_training_samples':sample_count,'epochs_completed':len(history),'best_calibration_auc':best_auc,
              'threshold':threshold,'threshold_method':'99.9th percentile of calibration negative crop probabilities',
              'evaluation':evaluation,'seed':args.seed,'elapsed_s':time.monotonic()-started,
              'limitations':'Generated negative labels may contain annotation omissions. Crop metrics are not whole-frame accuracy. GPU executes classical simulation, not quantum hardware.'}
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2))
    (args.output/'history.json').write_text(json.dumps(history,indent=2))
    progress('Complete',evaluation=evaluation,threshold=threshold)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--celeba',type=Path,required=True)
    parser.add_argument('--identities',type=Path,required=True)
    parser.add_argument('--background-zip',type=Path,required=True)
    parser.add_argument('--annotations',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=20)
    parser.add_argument('--batch-size',type=int,default=512)
    parser.add_argument('--layers',type=int,default=6)
    parser.add_argument('--pca-samples',type=int,default=4096)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--allow-small-test',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    try: run(args)
    except (ValueError,OSError,RuntimeError) as error: parser.exit(1,f'{error}\n')


if __name__=='__main__': main()
