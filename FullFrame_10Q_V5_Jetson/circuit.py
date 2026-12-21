"""Inference-only V5 RX / Rot / CNOT state vector. Build fixed operators once."""
import numpy as np
import torch

class Circuit(torch.nn.Module):
    def __init__(self,weights):
        super().__init__()
        self.weights=weights

    def prepare(self):
        # Fold the ten independent Rot gates and sequential CNOT permutation
        # into one complex matrix per layer, using the original MSB-first order.
        matrices=[]
        basis=np.arange(1024)
        for distance,layer in enumerate(self.weights.detach().cpu().numpy(),1):
            op=np.ones((1,1),np.complex64)
            perm=basis.copy()
            for wire,(p,t,o) in enumerate(layer.astype(np.float64)/2):
                a=np.exp(-1j*(p+o))*np.cos(t)
                b=-np.exp(1j*(p-o))*np.sin(t)
                op=np.kron(op,np.array([[a,b],[-b.conjugate(),a.conjugate()]],np.complex64))
                perm ^= ((perm>>(9-wire))&1)<<(9-(wire+distance)%10)
            matrices.append(op[np.argsort(perm)].T)
        self.register_buffer("unitaries",torch.from_numpy(np.ascontiguousarray(matrices)))
        bits=(basis[:,None]>>np.arange(9,-1,-1))&1
        self.register_buffer("bits",torch.from_numpy(bits.astype(bool)))
        self.register_buffer("signs",torch.from_numpy((1-2*bits[:,:3]).astype(np.float32)))

    def forward(self,x):
        h=x[:,None,:]*.5
        c,s=h.cos(),h.sin()
        state=torch.where(self.bits,torch.complex(torch.zeros_like(s),-s),
                          torch.complex(c,torch.zeros_like(c))).prod(dim=2)
        for op in self.unitaries.unbind():
            state=state @ op
        return (state.real.square()+state.imag.square()) @ self.signs
