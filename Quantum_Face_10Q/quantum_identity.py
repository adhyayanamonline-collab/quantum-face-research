"""Quantum-3 ensemble inference with batched state-vector simulation."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from vendor.src.preprocessing import FacePreprocessor
from vendor.src.quantum_encoding import QuantumEncoder
from vendor.src.ensemble import (EnsembleQCNN, circuit_a_low_frequency,
    circuit_b_mid_frequency, circuit_c_high_frequency)

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'vendor/models/ensemble_qcnn.pth'
YUNET = ROOT / 'models_10q/face_detection_yunet_2023mar.onnx'
torch.set_num_threads(1)
cv2.setNumThreads(1)


class FixedCircuit:
    """Compile the fixed gates after angle encoding into one small unitary."""
    def __init__(self, node, weights, axes):
        import pennylane as qml
        self.axes = axes
        n = len(axes)
        tape = node.construct((torch.zeros(n),weights.detach()), {})
        gates = tape.operations
        assert [g.name for g in gates[:n]] == ['R'+a for a in axes]
        order = list(range(n))
        matrix = np.eye(2**n, dtype=np.complex128)
        for op in gates[n:]:
            gate = qml.matrix(op,wire_order=order)
            matrix = np.asarray(gate,dtype=np.complex128) @ matrix
        self.transpose = matrix.T.copy()
        indices = np.arange(2**n)[:,None]
        self.signs = 1. - 2.*((indices >> np.arange(n-1,-1,-1)) & 1)

    def __call__(self, features):
        angles = features.detach().numpy().astype(np.float64) * .5
        state = np.ones((len(angles),1),dtype=np.complex128)
        for i,axis in enumerate(self.axes):
            a = angles[:,i]
            if axis=='Y':
                pair = np.stack([np.cos(a),np.sin(a)],axis=1)
            elif axis=='Z':
                pair = np.stack([np.exp(-1j*a),np.zeros_like(a)],axis=1)
            else:
                raise ValueError(axis)
            state = (state[:,:,None]*pair[:,None,:]).reshape(len(a),-1)
        final = state @ self.transpose
        return torch.from_numpy((np.abs(final)**2 @ self.signs).astype(np.float32))


class QuantumIdentity:
    """Strictly load the supplied 6/6/4 ensemble and its matching PCA and scaler."""
    def __init__(self):
        self.pre = FacePreprocessor()
        self.encoder = QuantumEncoder()
        weights = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
        self.net = EnsembleQCNN(num_classes=weights['classifier.weight'].shape[0])
        self.net.load_state_dict(weights, strict=True)
        self.net.eval()
        self.a = FixedCircuit(circuit_a_low_frequency,self.net.circuit_a.weights,'YYYYYY')
        self.b = FixedCircuit(circuit_b_mid_frequency,self.net.circuit_b.weights,'YYYZZZ')
        self.c = FixedCircuit(circuit_c_high_frequency,self.net.circuit_c.weights,'YZYZ')

    def angles(self, crops):
        features = [self.encoder.encode_ry_rz(self.encoder.reduce_dimensions(
            self.pre.preprocess(im).reshape(-1))) for im in crops]
        x = torch.tensor(np.stack(features), dtype=torch.float32)
        if x.shape[1] != 10 or not torch.isfinite(x).all():
            raise ValueError('Invalid PCA features')
        return x

    @torch.no_grad()
    def circuits(self, x):
        return self.a(x[:,:6]), self.b(x[:,2:8]), self.c(x[:,6:])

    @torch.no_grad()
    def direct(self, x):
        # The original qnodes index by wire. Transpose for PennyLane broadcasting.
        def measure(node, features, block):
            return torch.stack(node(features.T, block.weights), dim=-1).float()
        return (measure(circuit_a_low_frequency, x[:, :6], self.net.circuit_a),
                measure(circuit_b_mid_frequency, x[:, 2:8], self.net.circuit_b),
                measure(circuit_c_high_frequency, x[:, 6:], self.net.circuit_c))

    @torch.no_grad()
    def embed(self, crops):
        parts = self.circuits(self.angles(crops))
        vectors = F.normalize(self.net.fusion(*parts), dim=1).numpy()
        if vectors.shape != (len(crops), 512) or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
            raise ValueError('Invalid identity embedding')
        return vectors

    @torch.no_grad()
    def check(self):
        x = torch.rand(4,10)*np.pi
        parts = self.circuits(x)
        for direct, compiled in zip(self.direct(x),parts):
            torch.testing.assert_close(direct,compiled,rtol=1e-5,atol=1e-6)
        ref = self.net.extract_features(x)
        vec = F.normalize(self.net.fusion(*parts), dim=1)
        torch.testing.assert_close(vec, ref, rtol=1e-5, atol=1e-6)
        print('Circuit widths', [p.shape[1] for p in parts], 'fusion', tuple(vec.shape),
              'reference max error', (vec-ref).abs().max().item())
        print('Attention',self.net.fusion.get_attention_weights().tolist())
        for j in range(10):
            y = x.clone()
            y[:,j] += .5
            diff = (F.normalize(self.net.fusion(*self.circuits(y)),dim=1)-vec).abs().max()
            print('angle', j, 'change', float(diff))

if __name__=='__main__':
    QuantumIdentity().check()
