"""Hands-free identity preview and explicit, liveness-gated registration."""
import time
import tkinter as tk
from tkinter import messagebox, simpledialog
from collections import deque
from pathlib import Path
from identity_gallery import LiveIdentity, valid_name

GREEN = (106, 232, 81)
ORANGE = (0, 143, 255)
BLUE = (255, 194, 100)
BG = '#111923'
FG = '#f3f6fa'


class Matches:
    """Require fresh evidence on the current track before assigning a name."""
    def __init__(self, identity):
        self.identity = identity
        self.history = {}

    def update(self, frame, faces, now):
        history = {}
        labels = []
        for track, row in faces:
            last, votes = self.history.get(track, (-1., deque(maxlen=3)))
            if now-last > .55:
                votes.clear()
            name = None
            if self.identity.gallery.entries:
                vector = self.identity.encoder.encode(frame,row)
                name, _ = self.identity.gallery.lookup(vector)
            votes.append(name)
            history[track] = (now,votes)
            if name and len(votes)==3 and all(v==name for v in votes):
                labels.append((track,name,GREEN))
            else:
                labels.append((track,'Unknown',ORANGE))
        self.history = history
        return labels


class Camera:
    def __init__(self, root):
        self.root = root
        self.cap = None
        self.closed = self.paused = False
        self.enrollment = None
        self.notice = ''
        self.notice_until = 0.
        root.title('Face camera   |   10Q')
        root.configure(bg=BG)
        root.resizable(False,False)
        header = tk.Frame(root,bg=BG)
        header.pack(fill='x',padx=16,pady=12)
        self.title = tk.Label(header,text='Face camera',font=('Segoe UI',16,'bold'),bg=BG,fg=FG)
        self.title.pack(side='left')
        self.button = tk.Button(header,text='+  Register',command=self.register, state='disabled',
                   font=('Segoe UI',11,'bold'),bg='#85e6ca',fg='#0e2724',relief='flat',
                   padx=16,pady=5,cursor='hand2',activebackground='#aff2de')
        self.button.pack(side='right')
        self.count = tk.Label(header,bg=BG,fg='#b6c8da',font=('Segoe UI',10))
        self.count.pack(side='right',padx=14)
        self.image = tk.PhotoImage(width=640,height=480)
        self.image.put('#1c2936',to=(0,0,640,480))
        self.preview = tk.Label(root,image=self.image,bd=0,bg=BG)
        self.preview.pack()
        self.status = tk.Label(root,text='Loading local models...',font=('Segoe UI',12,'bold'),
                               bg=BG,fg=FG,anchor='w',wraplength=615)
        self.status.pack(fill='x',padx=16,pady=(10,3))
        self.hint = tk.Label(root,text='Starting camera',font=('Segoe UI',10),bg=BG,
                             fg='#b6c8da',anchor='w')
        self.hint.pack(fill='x',padx=16,pady=(0,12))
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.bind('<Escape>',lambda e:self.cancel() if self.enrollment else self.close())
        root.bind('<Key-q>',lambda e:self.close())
        root.bind('<Key-r>',lambda e:self.register() if not self.enrollment else None)
        root.report_callback_exception = self.error

    def error(self,typ,value,tb):
        import traceback
        traceback.print_exception(typ,value,tb)
        self.paused=True
        if self.cap is not None:
            self.cap.release()
        messagebox.showerror('Face camera',str(value),parent=self.root)
        self.close()

    def start(self):
        from concurrent.futures import ThreadPoolExecutor
        self.loader=ThreadPoolExecutor(max_workers=1)
        self.loading=self.loader.submit(self.load_models)
        self.loader.shutdown(wait=False)
        self.root.after(100,self.open_camera)

    def load_models(self):
        global cv2, np, infer, geometry, visible_scores, in_focus, pose, match
        from street_model import cv2,np,infer,load
        from live_street_10q import camera
        from liveness_10q import PresentationCheck,Challenge,pose
        from full_face import geometry,load_visibility,visible_scores
        from run_video_10q import in_focus
        from tracking_10q import MotionDetector,match
        from recognize_10q import session
        self.identity = session()
        self.matcher = Matches(self.identity)
        self.model = load()
        self.visibility = load_visibility()
        self.pad = PresentationCheck()
        self.challenge = Challenge()
        return camera,MotionDetector

    def open_camera(self):
        if self.closed:return
        if not self.loading.done():
            self.root.after(100,self.open_camera)
            return
        camera,MotionDetector=self.loading.result()
        self.cap, frame = camera()
        self.size = frame.shape[1],frame.shape[0]
        path = Path(__file__).resolve().parent/'models_10q/face_detection_yunet_2023mar.onnx'
        self.detector = MotionDetector(path,self.size,14)
        self.tracks = []
        self.frames = self.known = self.unknown = self.scored = 0
        self.last = time.monotonic()
        self.previous = 0
        self.button.configure(state='normal')
        self.cancel()
        print('Camera ready',self.size,'templates',len(self.identity.gallery.entries),flush=True)
        self.tick()

    def close(self):
        if self.closed:return
        self.closed = True
        if self.cap is not None:self.cap.release()
        self.root.destroy()
        print('Camera released',flush=True)

    def cancel(self,notice=''):
        self.enrollment = None
        self.challenge.reset()
        self.tracks.clear()
        self.matcher.history.clear()
        self.button.configure(text='+  Register',bg='#85e6ca')
        self.title.configure(text='Face camera')
        self.count.configure(text=f'{len(self.identity.gallery.entries)} registered')
        self.notice = notice
        self.notice_until = time.monotonic()+3
        self.hint.configure(text='Green = matched     Orange = unknown     R = register     Q = quit')

    def register(self):
        if self.paused or self.closed or not hasattr(self,'job'):return
        if self.enrollment:
            self.cancel('Registration canceled')
            return
        self.paused=True
        self.root.after_cancel(self.job)
        try:
            name=simpledialog.askstring('Register a face',
                'Enter the display name for a consenting person.\nAfter the live check, one encrypted template will be saved locally.',
                parent=self.root)
            if not name:return
            name=valid_name(name.strip())
            if any(n.casefold()==name.casefold() for n in self.identity.gallery.entries):
                raise ValueError('This name is already registered.')
            self.enrollment=LiveIdentity(self.identity.encoder,self.identity.gallery,name)
            self.tracks.clear()
            self.matcher.history.clear()
            self.challenge.reset()
            self.title.configure(text='Register face')
            self.button.configure(text='Cancel',bg='#ffd19e')
            self.hint.configure(text='One person only. Follow the prompts, then hold still. Esc cancels.')
        except ValueError as exc:
            messagebox.showwarning('Register a face',str(exc),parent=self.root)
        finally:
            self.paused=False
            self.root.focus_set()
            self.job=self.root.after(1,self.tick)

    def detect(self,frame,now):
        detector=self.detector
        detector.advance(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),self.tracks,now)
        boxes=detector.detect(frame)
        found=match(self.tracks,boxes,now)
        ordered=sorted(zip(boxes,detector.last_rows),key=lambda pair:-pair[0][2])
        rows={t:r for t,(_,r) in zip(found,ordered)}
        ready=[]
        for t,row in rows.items():
            x,y,w,h=np.rint(t.box).astype(int)
            c=cv2.resize(frame[y:y+h,x:x+w],(64,64),interpolation=cv2.INTER_AREA)
            t.blurred=not in_focus(c,getattr(t,'blurred',False))
            if not t.blurred and geometry(row,self.size):
                ready.append((t,c))
        passed=[]
        if ready:
            conf=visible_scores(self.visibility,[c for _,c in ready])
            passed=[pair for pair,v in zip(ready,conf) if np.isfinite(v) and v>=.75]
        valid={t for t,_ in passed}
        for t in self.tracks:
            if t not in valid:
                t.face=t.raw=t.score=None
        if passed:
            crops=[view for _,c in passed for view in (c,c[3:-3,3:-3],cv2.flip(c,1))]
            scores=infer(self.model,crops).reshape(-1,3)
            self.scored+=len(passed)
            for (t,_),s in zip(passed,scores):
                t.update(float(s[0]),float(s.mean()))
        return rows,[(t,rows[t]) for t,_ in passed if t.face]

    def capture(self,frame,rows,accepted,now):
        challenge=self.challenge
        if len(rows)!=1:
            challenge.step(now,reason='Only one person in view' if rows else 'Face the camera')
            self.enrollment.clear()
            return [],challenge.message
        track,row=next(iter(rows.items()))
        if row[2]<85 or row[14]<.78:
            challenge.step(now,reason='Move closer to the camera')
        else:
            valid=bool(accepted)
            pad=self.pad.score(frame,row) if valid else None
            challenge.step(now,track,pose(row),valid,pad,
                           'Hold still in good light' if track.blurred else 'Look straight and show your full face')
        result=self.enrollment.step(frame,row,track,challenge.passed,now)
        if self.enrollment.saved:
            self.cancel('Registered successfully. Camera recognition resumed.')
            print('Enrollment saved and gallery updated',flush=True)
            return [],self.notice
        if result=='Possible duplicate identity':
            self.cancel('This face may already be registered. No changes saved.')
            return [],self.notice
        prefix={'TURN1':'1/2   ','TURN2':'2/2   '}.get(challenge.phase,'')
        return ([(track,'Registering',BLUE)] if accepted else []), (result if challenge.passed else prefix+challenge.message)

    def tick(self):
        if self.closed or self.paused:return
        ok,frame=self.cap.read()
        if not ok:raise RuntimeError('Camera disconnected')
        now=time.monotonic()
        rows,accepted=self.detect(frame,now)
        if self.enrollment:
            labels,status=self.capture(frame,rows,accepted,now)
        else:
            labels=self.matcher.update(frame,accepted,now)
            n=sum(color==GREEN for _,_,color in labels)
            self.known+=n
            self.unknown+=len(labels)-n
            status=f'{n} matched     {len(labels)-n} unknown' if labels else (
                'Waiting for a clear, full face' if rows else 'Camera ready')
            if self.notice and now<self.notice_until:status=self.notice
        self.status.configure(text=status)
        view=cv2.flip(frame,1)
        for t,text,color in labels:
            x,y,w,h=np.rint(t.box).astype(int)
            x=self.size[0]-x-w
            cv2.rectangle(view,(x,y),(x+w,y+h),color,2)
            tw=cv2.getTextSize(text,0,.58,2)[0][0]+16
            l=max(0,min(x,self.size[0]-tw))
            top=y-28 if y>=28 else y
            cv2.rectangle(view,(l,top),(l+tw,top+28),color,-1)
            cv2.putText(view,text,(l+7,top+20),0,.58,(12,20,26),2,cv2.LINE_AA)
        head=f'P6\n{view.shape[1]} {view.shape[0]}\n255\n'.encode()
        self.image.configure(data=head+cv2.cvtColor(view,cv2.COLOR_BGR2RGB).tobytes(),format='PPM')
        self.frames+=1
        if now-self.last>4:
            print(f'frames={self.frames} fps={(self.frames-self.previous)/(now-self.last):.1f} classified={self.scored} green={self.known} orange={self.unknown}',flush=True)
            self.previous,self.last=self.frames,now
        self.job=self.root.after(1,self.tick)


if __name__=='__main__':
    window=tk.Tk()
    app=Camera(window)
    window.after(50,app.start)
    window.mainloop()

