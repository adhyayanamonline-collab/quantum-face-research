"""Calibrate whole-frame false alarms on reserved backgrounds; evaluate separate sources."""
import argparse
import csv
import json
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np
import torch
from gpu_gate import GPUQuantumGate
from dynamic_quantum import scan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--background-zip',type=Path,required=True)
    parser.add_argument('--calibration-frames',type=int,default=64)
    parser.add_argument('--test-per-class',type=int,default=32)
    parser.add_argument('--landmarks',type=Path,help='Official aligned CelebA landmarks for localization checks')
    parser.add_argument('--exclude-evaluation',type=Path,help='Previous development test results; reserve new test sources')
    args=parser.parse_args()
    landmarks={}
    if args.landmarks:
        lines=args.landmarks.read_text().splitlines()[2:]
        landmarks={row.split()[0]:np.array([int(v) for v in row.split()[1:]]).reshape(5,2) for row in lines}
    torch.set_num_threads(2);cv2.setNumThreads(2)
    gate=GPUQuantumGate(args.bundle,'cuda')
    if 'frame_evaluation' in gate.metadata:
        parser.error('This bundle is already frame-calibrated; read its saved frame-evaluation.json')
    records=[json.loads(line) for line in (args.bundle/'manifest.jsonl').read_text().splitlines()]
    excluded=set()
    if args.exclude_evaluation:
        excluded={row['group'] for row in json.loads(args.exclude_evaluation.read_text())['results']}
    splits=list(csv.DictReader((args.bundle/'split.csv').open()))
    rng=np.random.default_rng(71)
    def select(split,label,count):
        indices=[int(row['index']) for row in splits if row['split']==split and int(row['label'])==label
                 and not (split=='heldout' and row['group'] in excluded)]
        rng.shuffle(indices);selected=[];seen=set()
        for index in indices:
            if records[index]['group'] in seen: continue
            seen.add(records[index]['group']);selected.append(index)
            if len(selected)>=count: break
        if len(selected)<count: raise ValueError('Insufficient independent sources for frame evaluation')
        return selected
    calibration=select('calibration',0,args.calibration_frames)
    test_negative=select('heldout',0,args.test_per_class)
    test_positive=select('heldout',1,args.test_per_class)
    archive=zipfile.ZipFile(args.background_zip)
    def frame(index):
        row=records[index]
        if row['label']:
            image=cv2.imread(row['source'])
            # This is a real aligned CelebA face image, not a composited camera frame.
            return image
        image=cv2.imdecode(np.frombuffer(archive.read(row['member']),np.uint8),cv2.IMREAD_COLOR)
        x,y,w,h=row['box']
        return cv2.resize(image[y:y+h,x:x+w],(640,400),interpolation=cv2.INTER_LINEAR)
    calibration_scores=[]
    progress_path=args.bundle/'progress.json'
    state=json.loads(progress_path.read_text())
    started=time.monotonic()
    training_elapsed=state.get('elapsed_s',0)
    for number,index in enumerate(calibration):
        _,result=scan(frame(index),gate,1.0,512)
        calibration_scores.append(result['maximum_score'])
        state.update(phase='Calibrating whole-frame false alarms',calibrated_frames=number+1,
                     calibration_frames=len(calibration),backend='CUDA quantum state-vector simulator',
                     elapsed_s=training_elapsed+time.monotonic()-started)
        temp=args.bundle/'progress.tmp';temp.write_text(json.dumps(state,indent=2));temp.replace(progress_path)
        print(json.dumps({'phase':'frame calibration','completed':number+1,'total':len(calibration)}),flush=True)
    threshold=min(1.0,float(np.quantile(calibration_scores,0.95,method='higher'))+1e-6)
    results=[]
    for index in test_negative+test_positive:
        _,result=scan(frame(index),gate,threshold,512)
        result.update(index=index,expected_face=bool(records[index]['label']),group=records[index]['group'])
        if result['expected_face'] and landmarks:
            points=landmarks[Path(records[index]['source']).name]
            localized=False
            for detection in result['faces']:
                x,y,w,h=detection['box']
                inside=((points[:,0]>=x)&(points[:,0]<=x+w)&(points[:,1]>=y)&(points[:,1]<=y+h))
                if inside[2] and inside.sum()>=4: localized=True
            result['landmark_localized']=localized
        results.append(result)
        print(json.dumps({'phase':'independent frame test','completed':len(results),'total':len(test_negative)+len(test_positive)}),flush=True)
    archive.close()
    negatives=[r for r in results if not r['expected_face']]
    positives=[r for r in results if r['expected_face']]
    report={'calibration_frames':len(calibration),'calibration_threshold':threshold,
            'excluded_previous_test_source_groups':len(excluded),
            'calibration_false_alarms':int((np.array(calibration_scores)>=threshold).sum()),
            'test_negative_frames':len(negatives),'test_false_alarms':sum(r['face_detected'] for r in negatives),
            'test_positive_frames':len(positives),'test_face_present_detections':sum(r['face_detected'] for r in positives),
            'test_landmark_localized_faces':sum(r.get('landmark_localized',False) for r in positives) if landmarks else None,
            'localization_criterion':'Predicted window contains nose and at least 4 of 5 official aligned landmarks' if landmarks else None,
            'limitations':'Negative frames are resized annotation-excluded background crops. Positive frames are aligned CelebA portraits. These are not natural Jetson camera recordings or IoU localization metrics.',
            'elapsed_s':time.monotonic()-started,'results':results}
    (args.bundle/'frame-evaluation.json').write_text(json.dumps(report,indent=2))
    metadata=gate.metadata
    metadata['crop_threshold']=metadata['threshold']
    metadata['crop_evaluation_at_original_threshold']=metadata.pop('evaluation')
    metadata['threshold']=threshold
    metadata['threshold_method']=f'95th percentile of maximum window scores over {len(calibration)} reserved background frames'
    metadata['frame_evaluation']={k:v for k,v in report.items() if k!='results'}
    (args.bundle/'metadata.json').write_text(json.dumps(metadata,indent=2))
    state.update(phase='Complete',threshold=threshold,frame_evaluation=metadata['frame_evaluation'])
    temp=args.bundle/'progress.tmp';temp.write_text(json.dumps(state,indent=2));temp.replace(progress_path)
    print(json.dumps(metadata['frame_evaluation'],indent=2),flush=True)


if __name__=='__main__': main()
