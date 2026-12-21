import time
from pathlib import Path
while 'train saved' not in Path('wider.log').read_text():
    if Path('wider-error.log').stat().st_size:raise RuntimeError('Check wider-error.log')
    time.sleep(5)
from street_model import train
train()
