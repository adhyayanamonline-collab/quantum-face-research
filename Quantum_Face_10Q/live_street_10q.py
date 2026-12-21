"""Live street10 preview. No images or video are stored."""
from street_model import cv2, np, load, infer
from tracking_10q import MotionDetector, match
from full_face import geometry, load_visibility, visible_scores
from run_video_10q import ROOT, in_focus
from liveness_10q import Challenge, PresentationCheck, pose
import time
import pyopencl as cl

TITLE = 'Live | YuNet + CNN + 10Q | Liveness'

def camera():
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        cap = cv2.VideoCapture(0, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
            ok, frame = cap.read()
            if ok:
                return cap, frame
        cap.release()
    raise RuntimeError('Webcam 0 could not be opened')

def main(identity=None, finish_on_save=False):
    model = load()
    visibility = load_visibility()
    gpu = model.qlayer.gpu
    gpu.q = cl.CommandQueue(gpu.ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    forward = gpu.f
    events = []
    def profile(*args):
        event = forward(*args)
        events.append(event)
        return event
    gpu.f = profile
    print('Loaded street10.pth + visibility.pth. Full-face and blur filters enabled.')
    pad = PresentationCheck()
    challenge = Challenge()
    pad_count = passes = warnings = 0
    previous_phase = None
    cap, frame = camera()
    try:
        h,w = frame.shape[:2]
        size = (w,h)
        print(cap.getBackendName(), size)
        detector = MotionDetector(ROOT/'models_10q/face_detection_yunet_2023mar.onnx',size,14)
        tracks = []
        cv2.namedWindow(TITLE,cv2.WINDOW_AUTOSIZE)
        last = time.perf_counter()
        frames = previous = seen = blurred = partial = classified = yes = calls = 0
        fps = elapsed = 0.
        while True:
            now = time.perf_counter()
            detector.advance(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),tracks,now)
            boxes = detector.detect(frame)
            found = match(tracks,boxes,now)
            ordered = sorted(zip(boxes,detector.last_rows),key=lambda item:-item[0][2])
            seen += len(found)
            for t in tracks:
                if t not in found:
                    t.face = t.raw = t.score = None
            candidates, active, crops = [], [], []
            skip_blur = skip_partial = 0
            for t,(_,row) in zip(found,ordered):
                x,y,bw,bh = np.rint(t.box).astype(int)
                c = cv2.resize(frame[y:y+bh,x:x+bw],(64,64),interpolation=cv2.INTER_AREA)
                t.blurred = not in_focus(c,getattr(t,'blurred',False))
                if t.blurred:
                    skip_blur += 1
                elif not geometry(row,size):
                    skip_partial += 1
                else:
                    candidates.append((t,c))
                    continue
                t.face = t.raw = t.score = None
            if candidates:
                conf = visible_scores(visibility,[c for _,c in candidates])
                for (t,c),p in zip(candidates,conf):
                    if not np.isfinite(p) or p < .75:
                        skip_partial += 1
                        t.face = t.raw = t.score = None
                        continue
                    active.append(t)
                    crops.extend([c,c[3:-3,3:-3],cv2.flip(c,1)])
            blurred += skip_blur
            partial += skip_partial
            view = cv2.flip(frame,1)
            if crops:
                events.clear()
                scores = infer(model,crops).reshape(-1,3)
                calls += len(events)
                elapsed += sum(e.profile.end-e.profile.start for e in events)/1e6
                classified += len(active)
                for t,s in zip(active,scores):
                    t.update(float(s[0]),float(s.mean()))
                    yes += int(t.face)
                    x,y,bw,bh = np.rint(t.box).astype(int)
                    x = w-x-bw
                    color = (95,245,95) if t.face else (30,160,255)
                    label = ('Face ' if t.face else 'Reject ') + f'{t.score:.0%}'
                    cv2.rectangle(view,(x,y),(x+bw,y+bh),color,2)
                    for ink,thick in [((0,0,0),4),(color,2)]:
                        cv2.putText(view,label,(max(0,min(w-145,x)),max(21,y-6)),0,.65,ink,thick,cv2.LINE_AA)
            rgb = None
            if len(found)!=1:
                challenge.step(now, reason='One person at a time' if found else 'Face the camera')
            else:
                t = found[0]
                row = ordered[0][1]
                if row[2]<85 or row[14]<.78:
                    challenge.step(now,reason='Move closer to the camera')
                else:
                    valid = bool(t in active and t.face)
                    yaw = pose(row)
                    if valid:
                        rgb = pad.score(frame,row)
                        pad_count += 1
                    reason = 'Hold still in good light' if skip_blur else 'Look straight - show full face'
                    challenge.step(now,t,yaw,valid,rgb,reason)
            if identity is not None:
                single = len(found)==1
                identity_text = identity.step(
                    frame, ordered[0][1] if single else None, found[0] if single else None,
                    single and challenge.passed, now)
                if finish_on_save and identity.saved:
                    print('Enrollment confirmed. Closing enrollment camera.', flush=True)
                    break
            if previous_phase!=challenge.phase:
                passes += int(challenge.phase=='LIVE')
                warnings += int(challenge.phase=='WARN')
                print(f'event={challenge.phase} frame={frames} challenge_passes={passes} warnings={warnings}',flush=True)
                previous_phase=challenge.phase
            frames += 1
            now = time.perf_counter()
            if now-last>=2 or frames==1:
                fps = (frames-previous)/(now-last) if frames>1 else 0.
                print(f'frames={frames} fps={fps:.1f} yunet={seen} blur={blurred} visibility_skip={partial} classified={classified} accepted={yes} GPU_calls={calls} avg_ms={elapsed/max(calls,1):.4f} phase={challenge.phase} rgb_checks={pad_count} live_now={challenge.passed} passes={passes} warnings={warnings}',flush=True)
                previous,last = frames,now
            bar = np.full((134 if identity is not None else 100,w,3),(28,25,18),np.uint8)
            ink = (95,245,95) if challenge.passed else (60,90,255) if challenge.phase=='WARN' else (60,205,255)
            prefix = '1/2  ' if challenge.phase=='TURN1' else '2/2  ' if challenge.phase=='TURN2' else ''
            cv2.putText(bar,prefix+challenge.message,(12,28),0,.68,ink,2,cv2.LINE_AA)
            status = 'LIVE' if challenge.passed else 'CHECK FAILED' if challenge.phase=='WARN' else 'NOT VERIFIED'
            passive = '--' if rgb is None else f'{rgb:.0%}'
            cv2.putText(bar,f'Liveness: {status}    |    RGB model: {passive}',(12,57),0,.56,ink,1,cv2.LINE_AA)
            cv2.putText(bar,f'10Q OpenCL  |  {fps:.1f} FPS  |  R retry  |  Q / Esc quit',(12,85),0,.52,(235,245,250),1,cv2.LINE_AA)
            if identity is not None:
                cv2.putText(bar, identity_text, (12,116), 0, .55, (245,224,144), 1, cv2.LINE_AA)
            cv2.imshow(TITLE,np.vstack((view,bar)))
            key=cv2.waitKey(1)&255
            if key in (27,113,81) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)<1:
                break
            if key in (82,114):
                challenge.reset()
                if identity is not None:
                    identity.clear()
            ok,frame=cap.read()
            if not ok: raise RuntimeError('Webcam disconnected')
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print('Camera released')

if __name__=='__main__':
    main()
