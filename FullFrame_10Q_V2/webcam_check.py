from live import *
net=Segmenter()
other=Segmenter('v1')
cap=cv.VideoCapture(0,cv.CAP_DSHOW)
cap.set(3,640);cap.set(4,480)
try:
    assert cap.isOpened()
    results=[]
    for i in range(60):
        ok,f=cap.read()
        assert ok
        f=cv.flip(f,1)
        row=[f.mean(),f.std()]
        tiles=[]
        for model,width in [(other,128),(net,128),(net,192),(net,256)]:
            p=model.predict(f,width)
            row.extend([p.max(),(p>=.5).mean(),(p>=.7).mean()])
            t=cv.resize(views(f,p,.5)[0],(360,270))
            cv.putText(t,('V1' if model is other else 'V2')+f'  {width}px   0.50',(10,23),cv.FONT_HERSHEY_SIMPLEX,.55,(110,245,240),1,cv.LINE_AA)
            tiles.append(t)
        results.append(row)
        cv.imshow('AMD comparison | Q exit',np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))
        if cv.waitKey(1)&255 in (27,113):break
    print('Mean brightness, std, then peak and area at 0.5/0.7 for V1 128, V2 128/192/256')
    print(np.mean(results,axis=0))
    print('Max',np.max(results,axis=0))
finally:
    cap.release()
    cv.destroyAllWindows()
