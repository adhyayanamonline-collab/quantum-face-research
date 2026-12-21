from pathlib import Path
import numpy as np, json,hashlib
dest=Path('results')
report=json.loads((dest/'videos.json').read_text())
cut=json.loads(Path('calibration.json').read_text())['cut']
for name,sha in report['hashes'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha
for city in ['Sydney','Bangalore','New_Delhi']:
    frames=json.loads((dest/(city+'_gate.json')).read_text())
    masks=np.load(dest/(city+'_masks.npz'))['packed']
    assert len(frames)==len(masks)==120
    passed=0
    for frame,mask in zip(frames,masks):
        for r in frame:
            scores=r['scores']
            assert abs(sum(scores)-1)<1e-5
            assert r['accepted']==(np.argmax(scores)==2 and scores[2]>=cut)
            passed+=int(r['accepted'])
        if not any(r['accepted'] for r in frame):assert not mask.any()
    assert passed==report[city]['decoder_inputs']
    print(city,passed,'decoder inputs verified')
refs=json.loads(Path('v4_hashes.json').read_text(encoding='utf-8-sig'))
for ref in refs:
    assert hashlib.sha256(Path(ref['Path']).read_bytes()).hexdigest().upper()==ref['Hash'].upper()
print('Unchanged V4 root files',len(refs))
