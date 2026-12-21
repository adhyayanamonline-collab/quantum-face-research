"""Differentiable eight-qubit state-vector circuit on CPU or CUDA.

This simulates quantum gates; it is not a classical image-classification network.
"""
import math
import torch


class StateVectorVQC(torch.nn.Module):
    def __init__(self, layers=6, features=32):
        super().__init__()
        if layers < 1 or features < 8 or features % 8:
            raise ValueError("Use positive layers and a multiple of eight features")
        self.layers, self.features = layers, features
        self.weights = torch.nn.Parameter(torch.randn(layers, 8, 3)*0.15)
        indices = torch.arange(256, dtype=torch.long)
        permutations = []
        for layer in range(layers):
            distance = layer % 7 + 1
            for control in range(8):
                target = (control+distance) % 8
                permutations.append(indices ^ (((indices >> (7-control)) & 1) << (7-target)))
        self.register_buffer("cnot_permutations", torch.stack(permutations), persistent=False)

    @staticmethod
    def apply(state, matrix, wire):
        dimensions = [len(state)] + [2]*8
        moved = state.reshape(dimensions).movedim(wire+1, -1)
        shape = moved.shape
        pairs = moved.reshape(len(state), -1, 2)
        result = torch.matmul(pairs, matrix.transpose(-1, -2))
        return result.reshape(shape).movedim(-1, wire+1).reshape(len(state), 256)

    @staticmethod
    def rx(angle):
        cosine, sine = torch.cos(angle/2), torch.sin(angle/2)
        return torch.stack((torch.stack((cosine, -1j*sine), dim=-1),
                            torch.stack((-1j*sine, cosine), dim=-1)), dim=-2)

    @staticmethod
    def rotation(phi, theta, omega):
        cosine, sine = torch.cos(theta/2), torch.sin(theta/2)
        # PennyLane Rot(phi,theta,omega) = RZ(omega) RY(theta) RZ(phi).
        return torch.stack((torch.stack((torch.exp(-0.5j*(phi+omega))*cosine,
                                         -torch.exp(0.5j*(phi-omega))*sine)),
                            torch.stack((torch.exp(-0.5j*(phi-omega))*sine,
                                         torch.exp(0.5j*(phi+omega))*cosine))))

    def forward(self, inputs):
        if inputs.ndim != 2 or inputs.shape[1] != self.features:
            raise ValueError(f"Expected batch of {self.features} angles")
        complex_type = torch.complex128 if inputs.dtype == torch.float64 else torch.complex64
        state = torch.zeros(len(inputs), 256, dtype=complex_type, device=inputs.device)
        state[:, 0] = 1
        for layer in range(self.layers):
            block = layer % (self.features//8)
            for wire in range(8):
                state = self.apply(state, self.rx(inputs[:, block*8+wire]), wire)
                state = self.apply(state, self.rotation(*self.weights[layer, wire]), wire)
            for wire in range(8):
                state = state[:, self.cnot_permutations[layer*8+wire]]
        # Wire zero is the most significant bit; Born probability of |1>.
        face = state[:, 128:].abs().square().sum(dim=1).clamp(1e-6, 1-1e-6)
        return torch.stack((1-face, face), dim=1).log()


class LocalStateVectorVQC(StateVectorVQC):
    """Near-identity local entanglers and a direct mean-qubit measurement."""
    def __init__(self, layers=4, features=32):
        super().__init__(layers, features)
        if layers < features//8:
            raise ValueError('Every feature block must be encoded')
        torch.nn.init.normal_(self.weights, std=0.05)
        self.encoding_scales=torch.nn.Parameter(torch.full((features,),0.15))
        self.entanglers=torch.nn.Parameter(torch.full((layers,4),0.05))
        indices=torch.arange(256)
        population=sum(((indices>>bit)&1).float() for bit in range(8))/8
        self.register_buffer('population',population,persistent=False)

    @staticmethod
    def ry(angle):
        cosine,sine=torch.cos(angle/2),torch.sin(angle/2)
        return torch.stack((torch.stack((cosine,-sine),dim=-1),
                            torch.stack((sine,cosine),dim=-1)),dim=-2)

    @staticmethod
    def apply_pair(state,matrix,control,target):
        moved=state.reshape([len(state)]+[2]*8).movedim((control+1,target+1),(-2,-1))
        shape=moved.shape
        result=torch.matmul(moved.reshape(len(state),-1,4),matrix.transpose(-1,-2))
        return result.reshape(shape).movedim((-2,-1),(control+1,target+1)).reshape(len(state),256)

    def forward(self,inputs):
        if inputs.ndim!=2 or inputs.shape[1]!=self.features:
            raise ValueError('Invalid feature shape')
        complex_type=torch.complex128 if inputs.dtype==torch.float64 else torch.complex64
        state=torch.zeros(len(inputs),256,dtype=complex_type,device=inputs.device)
        state[:,0]=1
        for layer in range(self.layers):
            block=layer%(self.features//8)
            for wire in range(8):
                feature=block*8+wire
                state=self.apply(state,self.ry(inputs[:,feature]*self.encoding_scales[feature]).to(complex_type),wire)
                state=self.apply(state,self.rotation(*self.weights[layer,wire]),wire)
            for pair in range(4):
                control=(pair*2+layer%2)%8;target=(control+1)%8
                matrix=torch.block_diag(torch.eye(2,dtype=complex_type,device=inputs.device),
                                        self.ry(self.entanglers[layer,pair]).to(complex_type))
                state=self.apply_pair(state,matrix,control,target)
        readout=self.ry(inputs.new_tensor(math.pi/2)).to(complex_type)
        for wire in range(8): state=self.apply(state,readout,wire)
        face=(state.abs().square()*self.population).sum(dim=1).clamp(1e-6,1-1e-6)
        return torch.stack((1-face,face),dim=1).log()
