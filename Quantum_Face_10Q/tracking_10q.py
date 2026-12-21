"""Short-lived spatial tracks for independent webcam candidates."""
import numpy as np


def overlap(a, b):
    size = np.maximum(0, np.minimum(a[:2]+a[2:], b[:2]+b[2:])-np.maximum(a[:2], b[:2]))
    area = size.prod()
    return area / (a[2:].prod()+b[2:].prod()-area)


class Track:
    def __init__(self, box, now):
        self.box = box
        self.last = now
        self.flow = False
        self.raw = self.face = self.score = None

    def update(self, raw, score):
        old_raw, old_face = self.raw, self.face
        self.raw = raw >= .5
        self.score = score if self.score is None else .7*self.score + .3*score
        # Require a margin before reversing an established decision.
        self.face = self.score >= (.5 if old_face is None else .42 if old_face else .58)
        return int(old_raw is not None and old_raw != self.raw), int(old_face is not None and old_face != self.face)


def match(tracks, boxes, now):
    available = [t for t in tracks if now-t.last < (.35 if t.flow else .20)]
    active = []
    for box in sorted(boxes, key=lambda b: -b[2]):
        box = np.asarray(box, float)
        t = max(available, key=lambda t: overlap(t.box, box), default=None)
        if t is None or overlap(t.box, box) < .30:
            t = Track(box, now)
        else:
            available.remove(t)
            t.box = .5*t.box + .5*box
            t.last = now
        active.append(t)
    tracks[:] = active + available
    return active

class MotionDetector:
    def __init__(self, model, size=(480,360), minimum=40):
        self.size, self.minimum = size, minimum
        import cv2
        self.net = cv2.FaceDetectorYN.create(str(model), "", self.size, .72, .3)
        self.previous = None

    def detect(self, frame):
        import cv2
        h,w = frame.shape[:2]
        _, faces = self.net.detect(cv2.resize(frame,self.size))
        boxes = []
        self.last_rows = []
        if faces is not None:
            for row in faces:
                x,y,bw,bh = row[:4]*np.array([w/self.size[0],h/self.size[1],w/self.size[0],h/self.size[1]])
                side = min(round(max(bw*1.11,bh*.94)),w,h)
                if side < self.minimum:
                    continue
                left = max(0,min(w-side,round(x+bw/2-side/2)))
                top = max(0,min(h-side,round(y+bh*.5-side/2)))
                boxes.append((left,top,side,side))
                self.last_rows.append(row.copy())
        return boxes

    def advance(self, gray, tracks, now):
        """Move prior boxes only when several features agree in both directions."""
        import cv2
        old, self.previous = self.previous, gray
        for t in tracks:
            t.flow = False
            if old is None or now-t.last >= .35:
                continue
            x,y,w,h = np.rint(t.box).astype(int)
            points = cv2.goodFeaturesToTrack(old[y:y+h,x:x+w],40,.015,5)
            if points is None or len(points)<6:
                continue
            points += np.float32([x,y])
            new, ok, err = cv2.calcOpticalFlowPyrLK(old,gray,points,None)
            back, valid, _ = cv2.calcOpticalFlowPyrLK(gray,old,new,None)
            keep = (ok[:,0]>0)&(valid[:,0]>0)&(err[:,0]<25)&(np.linalg.norm(back-points,axis=2)[:,0]<1.5)
            delta = (new-points)[keep,0]
            if len(delta)<6:
                continue
            shift = np.median(delta,axis=0)
            if np.sum(np.linalg.norm(delta-shift,axis=1)<4)<max(6,len(points)*.35):
                continue
            pos = t.box[:2]+shift
            if np.all(pos>=0) and np.all(pos+t.box[2:]<=gray.shape[::-1]):
                t.box[:2] = pos
                t.flow = True
