from cascade import *
from pathlib import Path
import hashlib
root=Path('results')
v=json.loads((root/'videos.json').read_text())
e=json.loads(Path('v4_metrics.json').read_text())
assert v['hashes']==e['hashes']=={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ['cnn.pt','gate.pt']}
cut=e['cut']
for city in ['Sydney','Bangalore','New_Delhi']:
    frames=json.loads((root/(city+'_gate.json')).read_text())
    assert len(frames)==120
    regions=[b for frame in frames for b in frame]
    assert all(bool(b[3]>=cut)==b[4] for b in regions)
    assert sum(b[4] for b in regions)==v[city]['decoder_inputs']
    masks=np.load(root/(city+'_masks.npz'))['packed']
    assert masks.shape==(120,540,120)
    assert all(not mask.any() for frame,mask in zip(frames,masks) if not any(b[4] for b in frame))
    print(city,'gating and masks verified')
print('V3 checkpoint unchanged:',hashlib.sha256(Path('../FullFrame_10Q_V3/v3.pt').read_bytes()).hexdigest()==json.loads(Path('v3_reference.json').read_text())['checkpoint_sha256'])
