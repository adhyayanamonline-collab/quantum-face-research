"""Offline comparison on identity-disjoint CelebA validation and test splits."""
import csv
import io
import json
import zipfile
import random
import time
from collections import defaultdict
from identity_encoder import IdentityEncoder, YUNET, ROOT, unit, cv2, np

DATA=ROOT/'downloads'

def samples(enc, part, seed, n=100):
    people=defaultdict(list)
    ids=dict(line.split() for line in (DATA/'identity_CelebA.txt').read_text().splitlines())
    rng=random.Random(seed)
    detector=cv2.FaceDetectorYN.create(str(YUNET),'',(178,218),.8,.3)
    raw=[]; descriptors=[]; used=[]
    with zipfile.ZipFile(DATA/'celeba-local.zip') as z:
        for item in csv.DictReader(io.StringIO(z.read('list_eval_partition.csv').decode())):
            if item['partition']==str(part):
                name=item['image_id']
                people[ids[name]].append(name)
        candidates=sorted(k for k,v in people.items() if len(v)>=6)
        rng.shuffle(candidates)
        for key in candidates:
            photos=people[key]
            rng.shuffle(photos)
            usable=[]
            for name in photos[:12]:
                img=cv2.imdecode(np.frombuffer(z.read('img_align_celeba/img_align_celeba/'+name),np.uint8),1)
                detector.setInputSize((img.shape[1],img.shape[0]))
                rows=detector.detect(img)[1]
                if rows is None:continue
                row=max(rows,key=lambda r:r[2]*r[3])
                if row[2]<45:continue
                crop,desc=enc.features(img,row)
                usable.append((crop,desc))
                if len(usable)==6:break
            if len(usable)<6:continue
            used.append(key)
            for im,d in usable:
                raw.append(im)
                descriptors.append(d)
            if len(used)%20==0:print('split',part,'identities',len(used))
            if len(used)==n:break
    assert len(used)==n
    raw_vectors=np.vstack([enc.quantum.embed(raw[i:i+64]) for i in range(0,len(raw),64)])
    tiled=np.vstack([enc.fuse(descriptors[i:i+32]) for i in range(0,len(raw),32)])
    return set(used),dict(original=raw_vectors,three_circuit=tiled,sface=np.array(descriptors))

def comparisons(vectors):
    v=vectors.reshape(100,6,-1)
    gallery=unit(v[:50,:3].mean(1))
    probes=v[:,3:].reshape(300,-1)
    sims=probes@gallery.T
    best=sims.max(1)
    second=np.sort(sims,axis=1)[:,-2]
    correct=sims[:150].argmax(1)==np.repeat(np.arange(50),3)
    return best, best-second, correct

def metrics(arr, threshold):
    best,margin,correct=comparisons(arr)
    accepted=(best>=threshold)&(margin>=.05)
    return dict(threshold=float(threshold),rank1=int(correct.sum()),
                correct_accepts=int((correct&accepted[:150]).sum()),
                wrong_identity=int((~correct&accepted[:150]).sum()),
                known_rejected=int((~accepted[:150]).sum()),
                unknown_accepted=int(accepted[150:].sum()))

def main():
    enc=IdentityEncoder()
    print(enc.version)
    dev,cal=samples(enc,1,870)
    test,data=samples(enc,2,871)
    assert dev.isdisjoint(test)
    report={'version':enc.version,'known_people_per_split':50,'unknown_people_per_split':50,
        'gallery_images_per_person':3,'queries_per_person':3,'margin':.05}
    for key,arr in cal.items():
        best,margin,correct=comparisons(arr)
        # No wrong assignments on calibration, plus a small guard band.
        bad=np.r_[~correct,np.ones(150,dtype=bool)]
        floor=.4 if key!='original' else .75
        threshold=max(floor,float(best[bad].max())+.02)
        report[key]=dict(calibration=metrics(arr,threshold),test=metrics(data[key],threshold))
        print(key,report[key])
    (ROOT/'identity_benchmark.json').write_text(json.dumps(report,indent=2))
    print('done')

if __name__=='__main__':main()
