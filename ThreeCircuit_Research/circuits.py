"""Three different four-wire circuits with OpenCL adjoint and PyTorch reference."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT=Path(__file__).resolve().parent
# CNOT (control,target) in time order. Alternate direction and alternate center.
EDGES=[
    [[(0,1),(1,2),(2,3)],[(3,2),(2,1),(1,0)],[(0,1),(1,2),(2,3)]],
    [[(0,1),(2,3),(1,2),(3,0)],[(0,3),(2,1),(3,2),(1,0)],[(1,2),(3,0),(2,3),(0,1)]],
    [[(0,1),(0,2),(0,3)],[(0,2),(1,2),(3,2)],[(1,0),(1,2),(1,3)]]
]
NAMES=['chain','ring','star']
MASKS=[1,2,4,8,3,6,12,9]

def permutations():
    maps=[]
    for topology in EDGES:
        for layer in topology:
            dest=np.arange(16)
            for control,target in layer:
                dest ^= ((dest >> control)&1)<<target
            maps.extend([np.argsort(dest),dest])
    return np.array(maps,dtype=np.int32)

class AMD:
    def __init__(self):
        import pyopencl as cl
        self.cl=cl
        gpu=next(d for p in cl.get_platforms() for d in p.get_devices() if d.type & cl.device_type.GPU)
        self.device=gpu.vendor+' '+gpu.name+' '+gpu.driver_version
        self.ctx=cl.Context([gpu])
        self.queue=cl.CommandQueue(self.ctx)
        program=cl.Program(self.ctx,(ROOT/'vqc.cl').read_text()).build()
        self.kernel=program.run
        self.maps=self.input(permutations())

    def input(self,x):
        cl=self.cl
        return cl.Buffer(self.ctx,cl.mem_flags.READ_ONLY|cl.mem_flags.COPY_HOST_PTR,hostbuf=x)

    def run(self,angles,grad=None):
        assert angles.shape[1:]==(3,16,16) and angles.dtype==torch.float32
        x=self.input(angles.detach().contiguous().numpy())
        upstream=x if grad is None else self.input(grad.detach().contiguous().numpy())
        out=np.empty((*angles.shape[:-1],8 if grad is None else 16),np.float32)
        buffer=self.cl.Buffer(self.ctx,self.cl.mem_flags.WRITE_ONLY,out.nbytes)
        self.kernel(self.queue,(angles.numel()//16,),None,x,self.maps,upstream,buffer,np.int32(grad is not None))
        self.cl.enqueue_copy(self.queue,out,buffer,is_blocking=True)
        return torch.from_numpy(out)

class VQC(torch.autograd.Function):
    @staticmethod
    def forward(ctx,a,backend):
        ctx.save_for_backward(a)
        ctx.backend=backend
        return backend.run(a)

    @staticmethod
    def backward(ctx,grad):
        return ctx.backend.run(ctx.saved_tensors[0],grad),None

def reference(angles):
    # Independent CPU simulation using pairs of amplitudes and explicit CNOTs.
    signs=angles.new_tensor([[(-1)**((i&m).bit_count()) for m in MASKS] for i in range(16)])
    outputs=[]
    for branch,topology in enumerate(EDGES):
        t=angles[:,branch].reshape(-1,16)
        state=t.new_zeros(len(t),16)
        state[:,0]=1
        for r in range(4):
            for q in range(4):
                x,y=state.reshape(len(t),-1,2,2**q).unbind(2)
                a=t[:,4*r+q,None,None]*.5
                c,s=a.cos(),a.sin()
                state=torch.stack([x*c-y*s,x*s+y*c],2).reshape(-1,16)
            if r<3:
                for control,target in topology[r]:
                    state=state[:,[i^(1<<target) if i&(1<<control) else i for i in range(16)]]
        outputs.append((state.square()@signs).reshape(len(angles),16,8))
    return torch.stack(outputs,1)

class Head(nn.Module):
    def __init__(self,kind,backend=None):
        super().__init__()
        self.kind=kind
        self.backend=backend
        self.encoder=nn.Linear(128,384,bias=False)
        nn.init.orthogonal_(self.encoder.weight,gain=1.5)
        self.offset=nn.Parameter(torch.randn(3,1,16)*.45)
        self.register_buffer('center',torch.zeros(384))

    def raw(self,x):
        z=self.encoder(x).reshape(-1,3,16,8)*5
        if self.kind=='classical':
            # Parameter-matched classical control. Two bias vectors per branch.
            b,c=self.offset.chunk(2,-1)
            features=torch.tanh(z+b)*torch.cos(c)
        else:
            a,b=z.chunk(2,-1)
            zero=torch.zeros_like(a)
            angles=torch.cat([a,zero,b,zero],-1)+self.offset
            features=reference(angles) if self.backend is None else VQC.apply(angles,self.backend)
        return features.flatten(1)

    def forward(self,x):
        return F.normalize(self.raw(x)-self.center,dim=1)

def fuse(x,h):
    # Deliberately reserve 20% of cosine similarity for the new head.
    return F.normalize(torch.cat([x,.5*h],dim=1),dim=1)

def check(backend):
    rng=torch.Generator().manual_seed(821)
    angles=torch.randn(5,3,16,16,generator=rng,requires_grad=True)
    g=torch.randn(5,3,16,8,generator=rng)
    cpu=reference(angles.double())
    gpu=VQC.apply(angles,backend)
    d0=torch.autograd.grad(cpu,angles,g.double())[0]
    d1=torch.autograd.grad(gpu,angles,g)[0]
    errors={'measurement_max_abs':float((cpu-gpu).abs().max()),'adjoint_max_abs':float((d0-d1).abs().max())}
    if max(errors.values())>3e-5: raise RuntimeError(errors)
    return errors

if __name__=='__main__':
    backend=AMD()
    print(backend.device,check(backend))
