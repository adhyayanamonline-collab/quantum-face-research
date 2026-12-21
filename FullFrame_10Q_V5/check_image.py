from live import *
def check(image):
    frame=cv.imread(str(image))
    if frame is None: raise FileNotFoundError(image)
    net=Cascade()
    cut=threshold_value()
    result={}
    for width in [128,160,192,256,320]:
        start=net.decoded
        p=net.predict(frame,width,cut)
        assert net.decoded-start==net.accepted
        if not net.accepted:assert not np.any(p)
        result[width]=dict(candidates=net.last,decoded=net.decoded-start,mask_pixels=int((p>=.5).sum()))
        print(width,result[width])
    Path('image_test.json').write_text(json.dumps(result,indent=2))
    # No decoding if a partial class wins, even when a low threshold is requested.
    n=net.decoded
    ids,_=net.decode(np.array([[.1,.6,.3],[.9,.01,.09]]),None,None,.1)
    assert len(ids)==0 and net.decoded==n
if __name__=='__main__':check(sys.argv[1])
