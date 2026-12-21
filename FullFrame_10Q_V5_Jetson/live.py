from cascade import *
import argparse,os
os.chdir(Path(__file__).resolve().parent)

def threshold_value():
    return json.loads(Path('calibration.json').read_text())['cut']

def views(frame,prob,threshold):
    mask=(prob>=threshold).astype(np.uint8)*255
    cut=cv.bitwise_and(frame,frame,mask=mask)
    overlay=frame.copy()
    tint=cv.addWeighted(frame,.55,np.full_like(frame,(170,241,28)),.45,0)
    cv.copyTo(tint,mask,overlay)
    cv.drawContours(overlay,cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,(170,255,95),1,cv.LINE_AA)
    return overlay,cut,cv.cvtColor(mask,cv.COLOR_GRAY2BGR)

def clean_region(mask):
    # Work at a fixed scale so the border width follows the face size.
    prob=cv.resize(mask,(96,96),interpolation=cv.INTER_LINEAR)
    binary=(prob>=.60).astype(np.uint8)
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5))
    binary=cv.morphologyEx(binary,cv.MORPH_OPEN,kernel)
    n,labels,stats,centers=cv.connectedComponentsWithStats(binary,8)
    if n<2:return None
    # Ignore peripheral fragments, including parts of a neighboring face.
    values=stats[1:,4]/(1+np.sum((centers[1:]-47.5)**2,axis=1)/225)
    k=1+int(np.argmax(values))
    x,y,w,h,area=stats[k]
    if area<230 or np.linalg.norm(centers[k]-47.5)>29:return None
    component=(labels==k).astype(np.uint8)
    component=cv.morphologyEx(component,cv.MORPH_CLOSE,kernel)
    # Limit long protrusions, then soften the edge from inside only.
    guard=np.zeros_like(component)
    cv.ellipse(guard,tuple(np.rint(centers[k]).astype(int)),
               (min(34,round(w*.54)),min(40,round(h*.54))),0,0,360,1,-1)
    component &= guard
    dist=cv.distanceTransform(cv.copyMakeBorder(component,1,1,1,1,cv.BORDER_CONSTANT),cv.DIST_L2,5)[1:-1,1:-1]
    alpha=np.clip((dist-1.0)/2.1,0,1)
    alpha[prob<.5]=0
    return alpha if alpha.max()>0 else None

def refine_edges(source,alpha):
    # Use the source colors to trim background inside the uncertain outer rim.
    h,w=alpha.shape
    if min(h,w)<32:return alpha
    scale=min(1.,128/max(h,w))
    size=(round(w*scale),round(h*scale))
    small=cv.resize(source,size,interpolation=cv.INTER_AREA)
    a=cv.resize(alpha,size)
    dist=cv.distanceTransform((a>.5).astype(np.uint8),cv.DIST_L2,5)
    if dist.max()<6 or np.count_nonzero(a==0)<60:return alpha
    seeds=np.zeros_like(a,np.uint8)
    seeds[a>0]=cv.GC_PR_FGD
    # Protect shadows around the eyes and mouth. Only trim pixels with
    # stronger color evidence for the background than the face interior.
    colors=cv.cvtColor(small,cv.COLOR_BGR2YCrCb)[:,:,1:].astype(np.float32)
    center=np.median(colors[dist>=.55*dist.max()],axis=0)
    similar=np.linalg.norm(colors-center,axis=2)<31
    seeds[similar & (a>.55)]=cv.GC_FGD
    seeds[dist>=.54*dist.max()]=cv.GC_FGD
    cv.grabCut(small,seeds,None,None,None,1,cv.GC_INIT_WITH_MASK)
    keep=(seeds%2).astype(np.uint8)
    keep=cv.morphologyEx(keep,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))
    _,labels,stats,_=cv.connectedComponentsWithStats(keep)
    k=1+stats[1:,4].argmax()
    keep=(labels==k).astype(np.float32)
    if keep.sum()<.65*(a>.5).sum():return alpha
    return alpha*cv.resize(cv.GaussianBlur(keep,(3,3),.7),(w,h))

def cutouts(frame,net,bounds=None):
    h,w=frame.shape[:2]
    sx,sy=w/net.input_size[0],h/net.input_size[1]
    combined=np.zeros((h,w),np.float32)
    faces=[]
    for (x,y,s,_),mask in net.regions:
        alpha=clean_region(mask)
        if alpha is None:continue
        l,t,r,b=round(x*sx),round(y*sy),round((x+s)*sx),round((y+s)*sy)
        x0,y0,x1,y1=max(l,0),max(t,0),min(r,w),min(b,h)
        if x1<=x0 or y1<=y0:continue
        a=cv.resize(alpha,(r-l,b-t))[y0-t:y1-t,x0-l:x1-l]
        a=refine_edges(frame[y0:y1,x0:x1],a)
        a[a<.04]=0
        u,v,c,d=cv.boundingRect((a>0).astype(np.uint8))
        if min(c,d)<6:continue
        if bounds is not None:
            bounds[(x,y,s)]=(x0+u,y0+v,x0+u+c-1,y0+v+d-1)
        dest=combined[y0:y1,x0:x1]
        np.maximum(dest,a,out=dest)
        tile=(frame[y0+v:y0+v+d,x0+u:x0+u+c]*a[v:v+d,u:u+c,None]).astype(np.uint8)
        faces.append((x0+u,tile))
    return combined,[tile for _,tile in sorted(faces,key=lambda pair:pair[0])]

CNN_COLOR=(40,190,255)
VQC_COLOR=(96,238,118)

def preview(frame,faces,images,mode,net,boxes=True,bounds=None):
    if boxes:
        frame=frame.copy()
        sx,sy=frame.shape[1]/net.input_size[0],frame.shape[0]/net.input_size[1]
        for item in sorted(net.last,key=lambda r:r['accepted']):
            x,y,side=item['box']
            color=VQC_COLOR if item['accepted'] else CNN_COLOR
            rect=bounds.get((x,y,side)) if bounds and item['accepted'] else None
            if rect is None:
                # Estimate a face inside large context crops when no mask is available.
                dx=max(0,side-15)*.24
                dy=max(0,side-15)*.18
                rect=(round((x+dx)*sx),round((y+dy)*sy),
                      round((x+side-dx)*sx)-1,round((y+side-dy)*sy)-1)
            cv.rectangle(frame,rect[:2],rect[2:],color,2,cv.LINE_AA)
    w=frame.shape[1]
    height=max(110,min(230,round(frame.shape[0]*.46)))
    panel=np.zeros((height,w,3),np.uint8)
    tiles=faces if mode==0 else [images[mode-1]]
    if not tiles:
        msg='Waiting for a fully visible face'
        length=cv.getTextSize(msg,cv.FONT_HERSHEY_SIMPLEX,.54,1)[0][0]
        cv.putText(panel,msg,((w-length)//2,height//2),cv.FONT_HERSHEY_SIMPLEX,.54,(165,165,165),1,cv.LINE_AA)
    for i,tile in enumerate(tiles):
        l,r=i*w//len(tiles),(i+1)*w//len(tiles)
        h0,w0=tile.shape[:2]
        scale=min(max(1,r-l-10)/w0,(height-12)/h0)
        a,b=max(1,round(w0*scale)),max(1,round(h0*scale))
        left,top=(l+r-a)//2,(height-b)//2
        if r>l:
            panel[top:top+b,left:left+a]=cv.resize(tile,(a,b),interpolation=cv.INTER_AREA if scale<1 else cv.INTER_LINEAR)
    bar=np.full((36,w,3),24,np.uint8)
    stages=(('Custom CNN',len(net.last),CNN_COLOR),('VQC passed',net.accepted,VQC_COLOR),
            ('Segmented',len(faces),(245,245,245)))
    for i,(label,count,color) in enumerate(stages):
        text=f'{label}  {count}'
        scale=min(.6,w/1100)
        tw,th=cv.getTextSize(text,cv.FONT_HERSHEY_SIMPLEX,scale,1)[0]
        cv.putText(bar,text,((2*i+1)*w//6-tw//2,18+th//2),cv.FONT_HERSHEY_SIMPLEX,scale,color,1,cv.LINE_AA)
    return np.vstack((frame,bar,panel))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--video',type=Path)
    parser.add_argument('--frames',type=int,default=0)
    parser.add_argument('--detector',type=float,help='CNN proposal threshold, default from proposals.json')
    parser.add_argument('--threshold',type=float,default=None)
    parser.add_argument('--width',type=int,choices=(128,160,192,256,320),default=None)
    args=parser.parse_args()
    if args.width is None:args.width=256 if args.video else 128
    net=Cascade()
    if args.detector is not None:
        if not .1<=args.detector<=.95:raise ValueError('Use --detector from 0.1 to 0.95')
        net.spec['level']=args.detector
    title='V5 Jetson Face Segmentation'
    writer=cap=window=None
    boxes=True
    n=mode=0
    total_area=0.0
    active=0
    proposals=0
    totals={k:0 for k in CLASSES}
    threshold=threshold_value() if args.threshold is None else args.threshold
    if not 0<threshold<1: raise ValueError("Threshold must be between 0 and 1")
    try:
        if args.video:
            cap=cv.VideoCapture(str(args.video))
            ok,img=cap.read()
            if not ok: raise RuntimeError('Cannot open video')
            dst=Path('results')
            dst.mkdir(exist_ok=True)
            path=dst/(args.video.stem+"_V5"+time.strftime('_%Y%m%d_%H%M%S.mp4'))
            size=tuple(max(2,2*round(s*min(1,960/max(img.shape[:2]))/2)) for s in img.shape[1::-1])
            writer=cv.VideoWriter(str(path),cv.VideoWriter_fourcc(*'mp4v'),cap.get(5),size)
            if not writer.isOpened(): raise RuntimeError('Cannot create video')
            print('Saving silent overlay',path)
        else:
            from oak import Oak
            cap=Oak()
            ok,img=cap.read()
        if not args.headless:
            from window import Window
            window=Window(title+" - "+args.video.stem if args.video else title)
            if args.video and window.root.winfo_screenwidth()>=1800:
                window.root.geometry("+790+70")
        print('Capture' ,cap.getBackendName(),img.shape)
        start=time.perf_counter()
        while ok:
            frame=cv.resize(img,size) if writer else cv.flip(img,1)
            net.predict(frame,args.width,threshold)
            bounds={}
            prob,faces=cutouts(frame,net,bounds)
            images=views(frame,prob,.5)
            if writer:writer.write(images[0])
            total_area+=float(np.mean(prob>=.5))
            active+=int(np.any(prob>=.5))
            proposals+=len(net.last)
            counts={k:sum(r['label']==k for r in net.last) for k in CLASSES}
            for k in CLASSES:totals[k]+=counts[k]
            n+=1
            if n==1 or n%100==0:
                print("Frame",n,"CNN",len(net.last),"VQC",net.accepted,"segmented",len(faces),
                      "FPS",round(n/(time.perf_counter()-start),2),flush=True)
            if not args.headless:
                display=preview(frame,faces,(images[0],images[2]),mode,net,boxes,bounds)
                key=window.show(display)
                if key in (27,81,113): break
                if key in (66,98):boxes=not boxes
                if key in (77,109):mode=(mode+1)%3
                if key in (43,61):threshold=min(.999,threshold+.025)
                if key==45:threshold=max(.5,threshold-.025)
            if args.frames and n>=args.frames:break
            ok,img=cap.read()
        if not ok and writer and n<int(cap.get(7)):
            print("Video ended early. Saved a partial overlay.")
        print('Class counts',totals)
        print('CNN proposals',proposals,'accepted and decoded',net.decoded)
        print('Frames',n,'nonempty masks',active,'mean predicted area',total_area/max(1,n),'FPS',n/(time.perf_counter()-start))
    finally:
        if cap is not None:cap.release()
        if writer is not None:writer.release()
        if window is not None:window.close()
if __name__=='__main__':main()


