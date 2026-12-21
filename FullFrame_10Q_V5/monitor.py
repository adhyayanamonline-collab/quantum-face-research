"""Read the existing VQC pass without running a second circuit."""
import cv2 as cv
import numpy as np
from cascade import patch

class Monitor:
    def __init__(self,net):
        self.net=net
        self.index=0
        self.angles=self.z=None
        net.gate.project.register_forward_hook(self._input)
        net.gate.readout.register_forward_pre_hook(self._output)

    def _input(self,module,args,result):
        self.angles=result.detach().cpu().numpy()*1.65

    def _output(self,module,args):
        self.z=args[0].detach().cpu().numpy()

    def next(self):
        self.index=(self.index+1)%max(1,len(self.net.last))

    def display(self,base,frame,cut):
        panel=np.full((720,348,3),(30,24,21),np.uint8)
        ink=(246,242,234); muted=(184,168,155); green=(176,232,83)
        gold=(74,189,253); blue=(246,192,102); rail=(64,53,48)
        def text(x,y,s,color=ink,size=.5,weight=1):
            cv.putText(panel,s,(x,y),cv.FONT_HERSHEY_SIMPLEX,size,color,weight,cv.LINE_AA)
        def line(y):
            cv.line(panel,(20,y),(328,y),rail,1)
        def right(y,s,color=ink):
            text(326-cv.getTextSize(s,cv.FONT_HERSHEY_SIMPLEX,.5,1)[0][0],y,s,color)
        rows=self.net.last
        text(20,32,'10Q VQC',green,.72,2)
        right(31,'AMD simulation',muted)
        line(48)
        item=None
        if rows:
            self.index%=len(rows)
            i=self.index
            item=rows[i]
            small=cv.resize(frame,self.net.input_size,interpolation=cv.INTER_AREA)
            crop=patch(small,(*item['box'],0))
            panel[64:160,20:116]=cv.resize(crop,(96,96),interpolation=cv.INTER_LINEAR)
            text(130,84,f'Candidate {i+1} / {len(rows)}')
            text(130,113,'48 x 48 CNN crop',muted,.45)
            text(130,142,'N  Next candidate' if len(rows)>1 else 'VQC evaluated',blue,.45)
        else:
            self.index=0
            self.angles=self.z=None
            text(20,92,'Waiting for a candidate',muted,.59)
            text(20,126,'No circuit run on this frame',muted,.47)
        line(177)
        text(20,203,'RX angles',ink,.54)
        right(203,'radians',muted)
        for j in range(10):
            x=34+31*j
            cv.line(panel,(x,220),(x,292),rail,13)
            if item:
                val=float(self.angles[i,j])
                cv.rectangle(panel,(x-6,256),(x+6,256-round(36*val/1.65)),blue if val>=0 else gold,-1)
            cv.line(panel,(x-8,256),(x+8,256),muted,1)
            text(x-5,317,str(j),muted,.45)
        text(20,347,'Pauli Z measurements',ink,.54)
        for j in range(3):
            y=375+26*j
            text(20,y,f'Z{j}',muted)
            cv.rectangle(panel,(61,y-10),(231,y-3),rail,-1)
            if item:
                v=float(self.z[i,j])
                cv.rectangle(panel,(146,y-10),(146+round(v*85),y-3),blue if v>=0 else gold,-1)
                right(y,f'{v:+.4f}')
            else:right(y,'--',muted)
            cv.line(panel,(146,y-13),(146,y),muted,1)
        line(444)
        text(20,471,'Class scores',ink,.54)
        right(471,'Softmax',muted)
        for j,(s,color) in enumerate(zip(('Non-face','Partial','Full face'),(muted,gold,green))):
            y=501+32*j
            text(20,y,s,ink,.46)
            cv.rectangle(panel,(110,y-11),(252,y-3),rail,-1)
            if item:
                v=item['scores'][j]
                if v>0:cv.rectangle(panel,(110,y-11),(110+round(v*142),y-3),color,-1)
                right(y,f'{100*v:.1f}%',color)
            else:right(y,'--',muted)
            if j==2:
                x=110+round(cut*142)
                cv.line(panel,(x,y-16),(x,y+2),ink,1)
        text(20,596,f'Full-face cutoff   {100*cut:.1f}%',muted)
        line(613)
        if not item: msg,reason,color='IDLE','No CNN proposal',muted
        elif item['accepted']:msg,reason,color='PASS','Face sent to decoder',green
        else:
            msg,color='REJECT',gold
            reason={'full':'Full score below cutoff','partial':'Partial face predicted','non-face':'Non-face predicted'}[item['label']]
        text(20,646,msg,color,.71,2)
        text(20,672,reason,ink,.49)
        text(20,703,'V  Panel     M  View     Q  Exit',muted,.45)
        h=base.shape[0]
        if h<720:
            panel=cv.resize(panel,(round(348*h/720),h),interpolation=cv.INTER_AREA)
        elif h>720:
            panel=cv.copyMakeBorder(panel,0,h-720,0,0,cv.BORDER_CONSTANT,value=(30,24,21))
        return np.hstack((base,panel))
