"""Exercise recognition and user-encrypted persistence without opening a camera."""
from pathlib import Path
import tempfile
import zipfile
import time
import numpy as np
from recognize_10q import session, ROOT
from identity_gallery import LiveIdentity, Gallery


def main():
    from identity_encoder import cv2,YUNET
    from live_street_10q import load, load_visibility, PresentationCheck
    from street_model import infer
    with tempfile.TemporaryDirectory() as tmp:
        live = session('Test Person', tmp)
        net = live.encoder
        net.quantum.check()
        detector = cv2.FaceDetectorYN.create(str(YUNET),'',(178,218),.8,.3)
        # Distinct files, same person for the first group. No permanent enrollment.
        names = (ROOT/'downloads/identity_CelebA.txt').read_text().splitlines()
        groups = {}
        for line in names:
            name,person = line.split()
            groups.setdefault(person,[]).append(name)
        def views(z,person,count):
            result=[]
            for name in groups[person]:
                img=cv2.imdecode(np.frombuffer(z.read('img_align_celeba/img_align_celeba/'+name),np.uint8),1)
                rows=detector.detect(img)[1]
                if rows is None:continue
                result.append((img,max(rows,key=lambda r:r[2]*r[3])))
                if len(result)==count:return result
            raise ValueError('Cannot get test views')
        with zipfile.ZipFile(ROOT/'downloads/celeba-local.zip') as z:
            pictures=views(z,'2880',4)
            outsider=views(z,'2937',1)[0]
        frame,row=pictures[0]
        load_visibility()
        pad=PresentationCheck()
        face_gate=load()
        aligned,descriptor=net.features(frame,row)
        print('GPU gate loaded',infer(face_gate,[aligned]),'RGB check loaded',pad.score(frame,row))
        start=time.perf_counter()
        vec=net.encode(frame,row)
        print('Single embedding ms', (time.perf_counter()-start)*1000)
        assert vec.shape==(512,) and np.isclose(np.linalg.norm(vec),1)
        np.testing.assert_allclose(vec,net.fuse([descriptor,descriptor])[0],atol=1e-5)
        # Simulated liveness flags exercise the interface without saving a user's face.
        track=object()
        for i in range(5):
            live.step(frame,row,track,False,i*.25)
        assert not list(Path(tmp).iterdir())
        print('cross-photo cosine matrix')
        v=np.stack([net.encode(im,r) for im,r in pictures])
        print((v@v.T).round(3))
        for i,gain in enumerate([.97,1.,1.03]):
            im,r=cv2.convertScaleAbs(frame,alpha=gain),row
            print(live.step(im,r,track,True,2+i*.25))
        assert live.saved
        saved=next(Path(tmp).glob('*.qface'))
        assert b'Test Person' not in saved.read_bytes()
        gallery=Gallery(net.version,live.gallery.threshold,tmp)
        app=LiveIdentity(net,gallery)
        # Probe every remaining image including difficult false rejections.
        matches = 0
        for j,photo in enumerate(pictures[1:]):
            owner=object()
            for i in range(3):
                msg=app.step(*photo,owner,True,3+j+i*.25)
                if i<2:
                    assert 'Test Person' not in msg
            expected=gallery.lookup(v[j+1])[0]
            assert msg.startswith('Test Person') if expected else msg=='Identity: Unknown'
            print('New photo',j+1,msg)
            matches+=int(expected is not None)
        assert matches>0, 'No independent photo was recognized'
        print('Same-person photos accepted:',matches,'of 3')
        assert app.step(frame,row,track,False,6)=='Identity pending liveness'
        assert app.step(*outsider,object(),True,6.25)=='Identity: Unknown'
        print('Different identity: Unknown')
        assert app.step(None,None,None,False,7)=='Identity pending liveness'
        try:
            gallery.lookup(np.zeros(512))
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid vector accepted')
        print('PASS')
if __name__=='__main__':main()
