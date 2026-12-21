"""UI and identity state regression checks with synthetic vectors and temporary storage."""
import tempfile
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import tkinter as tk
import face_camera as app
from identity_gallery import Gallery
from liveness_10q import Challenge

def test_controls():
    with tempfile.TemporaryDirectory() as path:
        gallery=Gallery('test',.45,path)
        vectors=np.eye(2,512,dtype=np.float32)
        identity=SimpleNamespace(gallery=gallery,encoder=SimpleNamespace(encode=lambda f,r:vectors[f]))
        root=tk.Tk()
        root.withdraw()
        cam=app.Camera(root)
        cam.identity=identity
        cam.matcher=app.Matches(identity)
        cam.challenge=Challenge()
        cam.tracks=[]
        cam.button.configure(state='normal')
        cam.job=root.after(10000,lambda:None)
        cam.cancel()
        with patch('face_camera.simpledialog.askstring',return_value='Demo'):
            cam.button.invoke()
            assert cam.enrollment and cam.button['text']=='Cancel'
            cam.button.invoke()
            assert not cam.enrollment and not gallery.entries
            cam.button.invoke()
        # Synthetic test only. Never changes a real camera's liveness decision.
        cam.challenge=SimpleNamespace(passed=False,step=lambda *a:None,reset=lambda:None,
            phase='START',message='test')
        app.pose=lambda row:0.
        cam.pad=SimpleNamespace(score=lambda *a:1.)
        t=SimpleNamespace(blurred=False)
        class Track:
            blurred=False
        t=Track()
        row=np.ones(15)
        row[2]=120
        samples={t:row}
        for i in range(3):
            cam.capture(0,samples,[(t,row)],i*.3)
        assert not gallery.entries
        cam.challenge.passed=True
        for i in range(3):
            cam.capture(0,samples,[(t,row)],1+i*.3)
        assert list(gallery.entries)==['Demo'] and not cam.enrollment
        assert cam.button['text']=='+  Register'
        for i in range(3):
            result=cam.matcher.update(0,[(t,row)],2+i*.1)
        assert result==[(t,'Demo',app.GREEN)]
        assert cam.matcher.update(1,[(t,row)],2.3)==[(t,'Unknown',app.ORANGE)]
        assert cam.matcher.update(0,[],2.4)==[]
        assert cam.matcher.update(1,[(Track(),row)],2.5)[0][2]==app.ORANGE
        cam.close()
        print('PASS: registration, cancel, liveness requirement, return to camera, known and unknown labels')
if __name__=='__main__':test_controls()
