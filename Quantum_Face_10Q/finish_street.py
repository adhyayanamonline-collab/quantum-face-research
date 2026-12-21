import imageio_ffmpeg as ff,subprocess as sp,cv2
from pathlib import Path
root=Path('Sydney_v2')
src=root/'Sydney-10Q-v2.mp4'
p=root/'Sydney-street.mp4'
sp.run([ff.get_ffmpeg_exe(),'-v','error','-n','-i',str(src),'-t','1523.700','-map','0','-c','copy',str(p)],check=True)
c=cv2.VideoCapture(str(p))
print([c.get(i) for i in [3,4,5,7]])
assert c.get(7)==91422
c.set(1,91421)
assert c.read()[0]
c.release()
sp.run([ff.get_ffmpeg_exe(),'-v','error','-xerror','-i',str(p),'-map','0:a','-f','null','-'],check=True)
print('Validated audio, frame count and last picture')
