from live import *
net=Cascade()
monitor=Monitor(net)
cut=threshold_value()
frames=np.load('New_Delhi.npy',mmap_mode='r')
seen=set()
for f in frames:
    net.predict(f,256,cut)
    p,faces=cutouts(f,net)
    tiles=views(f,p,.5)
    base=preview(f,faces,(tiles[0],tiles[2]),0,'V5    New Delhi    VQC preview')
    for j in range(max(1,len(net.last))):
        display=monitor.display(base,f,cut)
        if net.last:
            row=net.last[monitor.index]
            probs=F.linear(torch.from_numpy(monitor.z[monitor.index]),net.gate.readout.weight,net.gate.readout.bias).softmax(0).detach().numpy()
            assert np.allclose(probs,row['scores'],atol=1e-6)
            tag='pass' if row['accepted'] else 'reject'
            if tag=='pass' and tag not in seen:cv.imwrite('results/live_vqc.jpg',display)
            monitor.next()
        else:
            tag='idle'
            assert monitor.z is None
        seen.add(tag)
    if len(seen)==3:break
print(seen)
assert len(seen)==3

