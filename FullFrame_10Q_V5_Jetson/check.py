from live import *
net=Cascade()
with torch.no_grad():
    ref=np.load("reference.npz")
    pred=net.gate.q(torch.from_numpy(ref['x']).to(net.dev))
    assert pred.is_cuda and next(net.cnn.parameters()).is_cuda
    print("AMD vs Jetson max error",np.max(np.abs(pred.cpu().numpy()-ref["y"])))
    np.testing.assert_allclose(pred.cpu().numpy(),ref["y"],atol=1e-5)
    frame=cv.imread("sample.png")
    net.predict(frame,256,threshold_value())
    bounds={}
    prob,faces=cutouts(frame,net,bounds)
    print("CNN VQC masks",len(net.last),net.accepted,len(faces),net.decoded)
    assert net.decoded==net.accepted and len(faces)>0
    cv.imwrite("jetson_test.jpg",preview(frame,faces,(),0,net,True,bounds))
    print("CUDA allocated",torch.cuda.memory_allocated())
