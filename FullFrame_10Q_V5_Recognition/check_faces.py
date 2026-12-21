"""Small identity check with existing local labeled images. No gallery writes."""
import zipfile
from recognition import Pipeline, cv, np, unit, match, ROOT

data = ROOT.parent / "ThreeCircuit_Research" / "data"
pipeline = Pipeline()
people,queries = {},[]
with zipfile.ZipFile(data/"celeba-local.zip") as archive:
    for i,row in enumerate(np.load(data/"test.npz")["images"][:24]):
        vectors = []
        for filename in row:
            raw = archive.read("img_align_celeba/img_align_celeba/"+filename)
            frame = cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_COLOR)
            _,found = pipeline.process(cv.flip(frame,1),128)
            if len(found)==1 and found[0][1] is not None:
                vectors.append(found[0][1])
        print(i,len(vectors),flush=True)
        if len(vectors)>=3 and i<16:
            people[str(i)] = unit(np.mean(vectors[:2],axis=0))
            queries.extend((str(i),v) for v in vectors[2:])
        elif i>=16:
            queries.extend(("Unknown",v) for v in vectors)
print("Enrolled",len(people),"Known / Unknown",sum(k!="Unknown" for k,v in queries),sum(k=="Unknown" for k,v in queries))
for t in [.55]:
    results=[(k,match(v,people,t)[0]) for k,v in queries]
    print(t,"correct known, wrong ID, unknown accepted",sum(y==k!="Unknown" for k,y in results),sum(y!=k and "Unknown" not in (y,k) for k,y in results),sum(k=="Unknown" and y!=k for k,y in results))

