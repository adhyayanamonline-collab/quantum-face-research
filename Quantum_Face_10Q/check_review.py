import csv,collections
from pathlib import Path
dest=Path('Sydney_v2')
uncertain={3,5,9,10,12,13,15,26,30,35,36,40,43,44,45,46,49,51,52,54,62,64,67,76,79,80,81,83,86,88,90,92,93,98,99,102,104,105,114,115,116,118,119,121,125}
background={2,21,48,60,84,108}
def label(i):
    return 'uncertain' if i in uncertain else 'background' if i in background else 'visible face'
samples=list(csv.DictReader((dest/'review.csv').open()))
lookup={(r['frame'],r['track']):r for r in samples}
def run():
    results=collections.Counter()
    with (dest/'review_results.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['sample','frame','track','visual_label','old_accept','new_accept'])
        for row in csv.DictReader((dest/'detections.csv').open()):
            key=row['frame'],row['track']
            if key in lookup:
                i=int(lookup[key]['sample'])
                a,b=int(row['old_accept']),int(row['new_accept'])
                results[label(i),a,b]+=1
                w.writerow([i,*key,label(i),a,b])
    print(results,sum(results.values()))
if __name__=='__main__':run()
