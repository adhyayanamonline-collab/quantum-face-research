from liveness_10q import ROOT, PresentationCheck, Challenge
import torch, cv2
torch.set_num_threads(1)
pad=PresentationCheck()
for path in sorted(ROOT.glob('image_*.jpg')):
    img=cv2.imread(str(path))
    h,w=img.shape[:2]
    det=cv2.FaceDetectorYN.create('models_10q/face_detection_yunet_2023mar.onnx','',(w,h),.60,.3)
    rows=det.detect(img)[1]
    print(path.name,None if rows is None else pad.score(img,max(rows,key=lambda row:row[2])))
for score,expected in [(.9,True),(.15,False)]:
    test=Challenge()
    track=object()
    for i in range(20):
        test.step(i/10,track,0,True,score)
        assert not test.passed
    for i in range(20,50):
        yaw=test.targets[int(test.phase[-1])-1]*.23 if test.phase.startswith('TURN') else 0.
        test.step(i/10,track,yaw,True,score)
    assert test.passed==expected
    test.step(5,object(),0,True,.99)
    assert not test.passed
    test.step(5.1)
    assert test.owner is None
print('Stationary, live, low score, track switch and absence tests passed')
