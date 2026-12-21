import glob,struct,shutil,cv2
from pathlib import Path
src=Path(glob.glob('../Sydney*.mp4')[0])
p=Path('Sydney_10Q/recovered.mp4')
off=1113628325
with src.open('rb') as f,p.open('wb') as out:
 left=off
 while left:
  b=f.read(min(left,8<<20))
  assert b
  out.write(b)
  left-=len(b)
 d=bytearray(f.read())
 assert d[79756:79760]==b'mdat' and d[79744:79752].hex()=='000132a8000132e8'
 for pos in (0,1176,1240):
  struct.pack_into('>I',d,pos,79744-pos)
 out.write(d[:79744])
 out.write(d[79752:9136288])
c=cv2.VideoCapture(str(p))
print('Reported',c.get(7))
c.set(1,90000)
print('Seek',c.get(1))
n=0
while c.grab(): n+=1
print('decoded from 90000:',n)
