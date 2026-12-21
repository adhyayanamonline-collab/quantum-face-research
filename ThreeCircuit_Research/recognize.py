"""Compare two local pictures. This reports cosine similarities only."""
import argparse
import numpy as np
import cv2
import torch
from prepare import models, descriptor
from circuits import AMD, fuse
from evaluate import load_head

class Recognizer:
    def __init__(self,gpu=True):
        self.detector,self.encoder=models()
        self.head,_=load_head('quantum',AMD() if gpu else None)

    @torch.no_grad()
    def encode(self,image):
        # For a picture with multiple people, use the largest detected face.
        d=descriptor(self.detector,self.encoder,image)
        if d is None: raise ValueError('No usable face detected')
        x=torch.from_numpy(d[None])
        h=self.head(x)
        return {'sface':d,'hybrid':fuse(x,h)[0].numpy(),'head_only':h[0].numpy()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('images',nargs=2)
    p.add_argument('--cpu',action='store_true')
    args=p.parse_args()
    net=Recognizer(not args.cpu)
    vectors=[]
    for path in args.images:
        image=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
        if image is None: raise ValueError('Cannot decode '+path)
        vectors.append(net.encode(image))
    for name in vectors[0]:
        print(name,'cosine similarity %.5f'%float(vectors[0][name]@vectors[1][name]))

if __name__=='__main__': main()
