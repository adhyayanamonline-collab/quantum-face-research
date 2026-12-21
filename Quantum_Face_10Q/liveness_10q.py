"""Local RGB presentation check and randomized head turn challenge."""
from pathlib import Path
from collections import deque
from statistics import median
import secrets
import math
import torch
from models_liveness.MiniFASNet import MiniFASNetV2, MiniFASNetV1SE
from models_liveness.generate_patches import CropImage

ROOT = Path(__file__).resolve().parent / 'models_liveness'

class PresentationCheck:
    def __init__(self):
        self.models = []
        self.crop = CropImage()
        for scale, factory, name in [
            (2.7, MiniFASNetV2, '2.7_80x80_MiniFASNetV2.pth'),
            (4., MiniFASNetV1SE, '4_0_0_80x80_MiniFASNetV1SE.pth')]:
            weights = torch.load(ROOT/name, map_location='cpu', weights_only=True)
            net = factory(conv6_kernel=(5,5))
            net.load_state_dict({k.removeprefix('module.'):v for k,v in weights.items()})
            self.models.append((scale,net.eval()))

    @torch.inference_mode()
    def score(self, frame, row):
        scores = []
        for scale, net in self.models:
            crop = self.crop.crop(frame, list(map(float,row[:4])), scale, 80, 80)
            x = torch.from_numpy(crop.transpose(2,0,1).copy()).float().unsqueeze(0)
            scores.append(float(net(x).softmax(1)[0,1]))
        result = sum(scores)/len(scores)
        if not math.isfinite(result):
            raise ValueError('Invalid presentation score')
        return result

def pose(row):
    left,right,nose = row[4:10].reshape(3,2)
    axis = right-left
    # Map motion to the mirrored preview.
    return -float((nose-(left+right)*.5)@axis)/max(1.,float(axis@axis))

class Challenge:
    def __init__(self):
        self.reset()

    def reset(self):
        self.owner = None
        self.phase = 'START'
        self.targets = [secrets.choice((-1,1)) for _ in range(2)]
        self.held = 0
        self.last = self.since = 0.
        self.history = deque(maxlen=9)
        self.center = []
        self.baseline = 0.
        self.passed = False
        self.message = 'Face the camera'
        self.done_at = None

    def step(self, now, owner=None, yaw=0., quality=False, pad=None, reason='Face the camera'):
        self.passed = False
        if owner is None:
            self.reset()
            self.message = reason
            return
        if self.owner is not owner or now-self.last>.55 or (self.phase not in ('START','LIVE','WARN') and now-self.since>10):
            self.reset()
            self.owner = owner
            self.since = now
        self.last = now
        delta = yaw-self.baseline
        if self.phase in ('WARN','LIVE') and now-self.done_at >= (3 if self.phase=='WARN' else 15):
            self.reset()
            self.message = 'Start a new check'
            return
        if self.phase=='WARN':
            self.message = 'Spoof suspected - check lighting and retry'
            return
        if self.phase in ('TURN1','TURN2'):
            target = self.targets[int(self.phase[-1])-1]
            self.message = 'Turn your head ' + ('LEFT' if target<0 else 'RIGHT')
            self.held = self.held+1 if target*delta>.16 and now-self.since>.18 else 0
            if self.held>=2:
                self.phase='BACK1' if self.phase=='TURN1' else 'BACK2'
                self.held=0
                self.since=now
                self.history.clear()
                self.message='Look straight again'
            return
        if self.phase=='START':
            if not quality or abs(yaw)>.19:
                self.center.clear()
                self.message=reason if not quality else 'Look straight ahead'
                return
            self.center.append(yaw)
            self.message='Hold still - starting check'
            if len(self.center)>=4:
                self.baseline=median(self.center)
                self.phase='TURN1'
                self.since=now
            return
        if abs(delta)>.105:
            self.held=0
            self.history.clear()
            self.message='Look straight again'
            return
        if self.phase=='BACK1':
            self.held+=1
            self.message='Hold at center'
            if self.held>=3:
                self.phase='TURN2'
                self.since=now
                self.held=0
            return
        if not quality or pad is None or not math.isfinite(pad):
            self.message=reason
            self.history.clear()
            return
        self.history.append(pad)
        self.message='Hold still - checking for spoofing'
        if len(self.history)<6:
            return
        if median(self.history)<.60 or pad<.50:
            self.phase='WARN'
            self.done_at=now
            self.message='Spoof suspected - check lighting and retry'
            return
        if self.phase!='LIVE':
            self.done_at=now
        self.phase='LIVE'
        self.passed=True
        self.message='LIVE - challenge and RGB check passed'

