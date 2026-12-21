from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,hashlib
root=Path('downloads')
size=169001437
step=4*1024*1024
def get(i):
    p=root/f'cifar100-{i}.part'
    end=min(i+step,size)-1
    for attempt in range(5):
        if p.exists() and p.stat().st_size==end-i+1: return p
        subprocess.run(['curl.exe','-fsSL','--max-time','100','--range',f'{i}-{end}','-o',str(p),'https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz'])
    if p.stat().st_size!=end-i+1: raise IOError(p)
    return p
with ThreadPoolExecutor(6) as pool:
    files=list(pool.map(get,range(0,size,step)))
data=b''.join(p.read_bytes() for p in files)
assert hashlib.md5(data).hexdigest()=='eb9058c3a382ffc7106e4002c42a8d85'
(root/'cifar100-verified.tar.gz').write_bytes(data)
print('Verified CIFAR100',len(data))
