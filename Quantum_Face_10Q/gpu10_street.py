"""OpenCL implementation of the 10-wire RX / Rot / CNOT classifier."""
from pathlib import Path
import numpy as np
import pyopencl as cl
import torch

def matrices(w):
    # Rot(phi,theta,omega) = RZ(omega) RY(theta) RZ(phi).
    # Rot is sinusoidal in each half angle, so dRot/dx = Rot(x+pi)/2.
    angles=w.detach().numpy().reshape(30,1,3).astype(np.float64)
    p,t,o=((angles+np.vstack([np.zeros(3),np.pi*np.eye(3)]))/2).transpose(2,0,1)
    a=np.exp(-1j*(p+o))*np.cos(t)
    b=-np.exp(1j*(p-o))*np.sin(t)
    g=np.stack([a,b,-b.conj(),a.conj()],axis=-1)
    g[:,1:]*=0.5
    return np.ascontiguousarray(g,np.complex64)

class GPU:
    def __init__(self):
        self.device=next(d for p in cl.get_platforms() for d in p.get_devices()
                         if d.type & cl.device_type.GPU and d.max_work_group_size>=256)
        self.ctx=cl.Context([self.device])
        self.q=cl.CommandQueue(self.ctx)
        program=cl.Program(self.ctx,Path(__file__).with_name('circuit_street.cl').read_text()).build()
        self.f,self.b,self.reduce=program.forward10,program.backward10,program.reduce90
        mappings=[]
        for distance in (1,2,3):
            i=np.arange(1024,dtype=np.int32)
            for wire in range(10):
                i ^= ((i>>(9-wire))&1)<<(9-(wire+distance)%10)
            mappings.append(i)
        self.inv=self.buf(np.stack(mappings))
        self.perm=self.buf(np.argsort(mappings,axis=1).astype(np.int32))
        self.dx=self.alloc(256*10*4*32)
        self.dw=self.alloc(256*90*4*32)
        print('OpenCL GPU:',self.device.vendor,self.device.name,flush=True)

    def alloc(self,n):
        return cl.Buffer(self.ctx,cl.mem_flags.READ_WRITE,n)

    def buf(self,x):
        return cl.Buffer(self.ctx,cl.mem_flags.READ_ONLY|cl.mem_flags.COPY_HOST_PTR,hostbuf=x)

class Circuit(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,gpu):
        n=len(x)
        assert 0<n<=32 and x.shape[1]==10 and w.shape==(3,10,3)
        ctx.gpu=gpu
        ctx.g=gpu.buf(matrices(w))
        ctx.s=gpu.alloc(n*1024*8)
        z=np.empty((n,256,2),np.float32)
        out=gpu.alloc(z.nbytes)
        gpu.f(gpu.q,(n*256,),(256,),gpu.buf(np.ascontiguousarray(x.numpy(),np.float32)),ctx.g,gpu.perm,ctx.s,out)
        cl.enqueue_copy(gpu.q,z,out)
        return torch.from_numpy(z.sum(1))

    @staticmethod
    def backward(ctx,dy):
        gpu=ctx.gpu
        n=len(dy)
        gpu.b(gpu.q,(n*256,),(256,),ctx.s,ctx.g,gpu.inv,gpu.buf(dy.contiguous().numpy()),gpu.dw,gpu.dx)
        dx=np.empty((n,10,256),np.float32)
        cl.enqueue_copy(gpu.q,dx,gpu.dx)
        result=np.empty((3,10,3),np.float32)
        out=gpu.alloc(result.nbytes)
        gpu.reduce(gpu.q,(90*256,),(256,),gpu.dw,out,np.int32(n))
        cl.enqueue_copy(gpu.q,result,out)
        return torch.from_numpy(dx.sum(2)),torch.from_numpy(result),None

class OpenCLLayer(torch.nn.Module):
    def __init__(self,weights):
        super().__init__()
        self.weights=weights
        self.gpu=GPU()

    def forward(self,x):
        return Circuit.apply(x,self.weights,self.gpu)

if __name__=='__main__':
    from train_face_10q import VQC
    torch.manual_seed(42)
    ref=VQC().qlayer
    layer=OpenCLLayer(torch.nn.Parameter(ref.weights.detach().clone()))
    for n in (1,32,7):
        x=(torch.rand(n,10)*6.28).requires_grad_()
        y=ref(x)
        x2=x.detach().clone().requires_grad_()
        z=layer(x2)
        dy=torch.randn_like(y)
        ref.zero_grad()
        layer.zero_grad()
        y.backward(dy)
        z.backward(dy)
        torch.testing.assert_close(x.grad,x2.grad,atol=2e-5,rtol=2e-5)
        print("Input gradient max error",float((x.grad-x2.grad).abs().max()))
        print(n,'max errors',float((y-z).abs().max()),float((ref.weights.grad-layer.weights.grad).abs().max()))
        torch.testing.assert_close(y,z,atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(ref.weights.grad,layer.weights.grad,atol=2e-5,rtol=1e-5)
