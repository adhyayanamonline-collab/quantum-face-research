import unittest
import numpy as np
import pennylane as qml
import torch
from torch_quantum import LocalStateVectorVQC


class LocalCircuitTest(unittest.TestCase):
    def compare(self,device,dtype):
        torch.manual_seed(15)
        model=LocalStateVectorVQC().to(device=device,dtype=dtype)
        inputs=torch.randn(2,32,device=device,dtype=dtype,requires_grad=True)
        reference_inputs=inputs.detach().cpu().double().requires_grad_()
        reference={name:value.detach().cpu().double().requires_grad_() for name,value in model.named_parameters()}
        @qml.qnode(qml.device('default.qubit',wires=8),interface='torch',diff_method='backprop')
        def circuit(x,w,s,e):
            for layer in range(4):
                for wire in range(8):
                    qml.RY(x[layer*8+wire]*s[layer*8+wire],wires=wire)
                    qml.Rot(*w[layer,wire],wires=wire)
                for pair in range(4):
                    control=(pair*2+layer%2)%8
                    qml.CRY(e[layer,pair],wires=[control,(control+1)%8])
            for wire in range(8): qml.RY(np.pi/2,wires=wire)
            return [qml.expval(qml.PauliZ(wire)) for wire in range(8)]
        expected=torch.stack([(1-torch.stack(circuit(row,reference['weights'],reference['encoding_scales'],reference['entanglers'])).mean())/2 for row in reference_inputs])
        actual=model(inputs).exp()[:,1]
        tolerance=2e-5 if dtype==torch.float32 else 1e-9
        np.testing.assert_allclose(actual.detach().cpu(),expected.detach(),atol=tolerance,rtol=tolerance)
        actual.sum().backward();expected.sum().backward()
        for name,value in model.named_parameters():
            np.testing.assert_allclose(value.grad.cpu(),reference[name].grad,atol=tolerance,rtol=tolerance)
        np.testing.assert_allclose(inputs.grad.cpu(),reference_inputs.grad,atol=tolerance,rtol=tolerance)

    def test_cpu_outputs_and_gradients(self): self.compare('cpu',torch.float64)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_outputs_and_gradients(self): self.compare('cuda',torch.float32)


if __name__=='__main__': unittest.main()
