from live import *
net=Cascade()
cut=threshold_value()
p=np.zeros((24,24),np.float32)
p[5:19,6:18]=1;p[1:4,1:4]=1
assert clean_region(p)[10,10]==0 and clean_region(p)[48,48]==1
assert clean_region(np.zeros_like(p)) is None
for city in ['New_Delhi','Bangalore','Sydney']:
    frames=np.load(city+'.npy',mmap_mode='r')
    before=after=count=0
    best=-1
    for i,frame in enumerate(frames):
        raw=net.predict(frame,256,cut)
        prob,faces=cutouts(frame,net)
        before+=int((raw>=.5).sum());after+=int((prob>=.5).sum())
        count+=len(faces)
        if not net.accepted:assert not faces and not prob.any()
        if i==0 or len(faces)>0:
            overlay,_,mask=views(frame,prob,.5)
            status=f'V4   {city}   CNN {len(net.last)}   VQC pass {net.accepted}   Cut {cut:.2f}   M view   Q exit'
            for mode in range(3):
                display=preview(frame,faces,(overlay,mask),mode,status)
                assert np.array_equal(display[:frame.shape[0]],frame)
                if mode==0 and faces and max(f.size for f in faces)>best:
                    best=max(f.size for f in faces)
                    cv.imwrite('results/'+city+'_preview.jpg',display)
    print(city,count,before,after)
