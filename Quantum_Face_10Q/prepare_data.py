"""Prepare classifier samples from the local CelebA and official CIFAR-100 archives."""
import csv, hashlib, io, pickle, random, sys, tarfile, zipfile
from pathlib import Path
import cv2
import numpy as np

root=Path(__file__).resolve().parent
src=root/'downloads'
dest=root/'Dataset25k'
rng=random.Random(42)
if 'faces' in sys.argv:
    with zipfile.ZipFile(src/'celeba-local.zip') as z:
        rows=csv.DictReader(io.TextIOWrapper(z.open('list_eval_partition.csv')))
        names=[r['image_id'] for r in rows if r['partition']=='0']
        for name in sorted(rng.sample(names,30000)):
            target=dest/'faces'/('celeba_'+name)
            if not target.exists():
                target.write_bytes(z.read('img_align_celeba/img_align_celeba/'+name))
        print('Prepared 30000 CelebA training images')
if 'nonfaces' in sys.argv:
    path=src/'cifar100-verified.tar.gz'
    with path.open('rb') as f:
        if hashlib.file_digest(f,'md5').hexdigest()!='eb9058c3a382ffc7106e4002c42a8d85':
            raise ValueError('CIFAR-100 digest mismatch')
    with tarfile.open(path) as t:
        def read(name):
            return pickle.load(t.extractfile('cifar-100-python/'+name),encoding='bytes')
        people=read('meta')[b'coarse_label_names'].index(b'people')
        train=read('train')
        ids=[i for i,c in enumerate(train[b'coarse_labels']) if c!=people]
        for i in sorted(rng.sample(ids,25000)):
            target=dest/'nonfaces'/f'cifar100_{i:05}.png'
            image=train[b'data'][i].reshape(3,32,32).transpose(1,2,0)[:,:,::-1]
            if not target.exists() and not cv2.imwrite(str(target),image):
                raise IOError(target)
        print('Prepared 25000 CIFAR training images excluding the people superclass')
