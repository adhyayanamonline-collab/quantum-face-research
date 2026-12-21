"""Enroll once and verify with fresh frames, a new challenge and a reloaded gallery."""
from recognize_10q import session
from identity_gallery import Gallery, LiveIdentity
from live_street_10q import main as preview
import time

class Verification(LiveIdentity):
    def step(self,frame,row,track,verified,now):
        previous=self.last_sample
        result=super().step(frame,row,track,verified,now)
        if verified and self.last_sample!=previous:
            if result.startswith('Me   cosine '):
                print('MATCH after three checks, similarity',result.split()[-1],flush=True)
            elif result=='Identity: Unknown':
                print('Unknown',flush=True)
        return result

if __name__=='__main__':
    enrollment=session('Me')
    print('ENROLL starting',flush=True)
    preview(enrollment,finish_on_save=True)
    if enrollment.saved:
        g=enrollment.gallery
        reload=Gallery(enrollment.encoder.version,g.threshold,g.folder,g.margin)
        assert 'Me' in reload.entries and reload.entries['Me'].shape==(512,)
        check=Verification(enrollment.encoder,reload)
        del g,enrollment
        print('VERIFY reloaded encrypted 512-D template. Fresh challenge required.',flush=True)
        time.sleep(1)
        preview(check)
