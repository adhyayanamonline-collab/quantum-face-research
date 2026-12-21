from pathlib import Path
import time,json
while True:
    if Path('v2train-error.log').stat().st_size>0:
        print(Path('v2train-error.log').read_text()[-500:])
        if 'Traceback' in Path('v2train-error.log').read_text():raise RuntimeError('training failed')
    p=Path('models_street/training.json')
    try:
        if p.exists() and len(json.loads(p.read_text()))==10:break
    except ValueError: pass
    time.sleep(8)
best=max(json.loads(p.read_text()),key=lambda row:row['validation'])
print('Chosen epoch',best)
from render_street import render
render()
