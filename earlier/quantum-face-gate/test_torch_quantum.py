import unittest
import numpy as np
import pennylane as qml
import torch
from torch_quantum import StateVectorVQC


class CircuitEquivalenceTest(unittest.TestCase):
    def compare(self, device, dtype):
        torch.manual_seed(12)
        model = StateVectorVQC(layers=6, features=32).to(device=device, dtype=dtype)
        values = torch.randn(2, 32, device=device, dtype=dtype, requires_grad=True)
        reference_weights = model.weights.detach().cpu().double().requires_grad_()
        reference_values = values.detach().cpu().double().requires_grad_()
        @qml.qnode(qml.device('default.qubit', wires=8), interface='torch', diff_method='backprop')
        def circuit(inputs, weights):
            for layer in range(6):
                block = layer % 4
                for wire in range(8):
                    qml.RX(inputs[block*8+wire], wires=wire)
                    qml.Rot(*weights[layer, wire], wires=wire)
                for wire in range(8):
                    qml.CNOT(wires=[wire, (wire+layer+1)%8])
            return qml.expval(qml.PauliZ(0))
        reference = torch.stack([(1-circuit(row, reference_weights))/2 for row in reference_values])
        actual = model(values).exp()[:, 1]
        tolerance = 2e-5 if dtype == torch.float32 else 1e-9
        np.testing.assert_allclose(actual.detach().cpu(), reference.detach(), atol=tolerance, rtol=tolerance)
        actual.sum().backward(); reference.sum().backward()
        np.testing.assert_allclose(model.weights.grad.cpu(), reference_weights.grad, atol=tolerance, rtol=tolerance)
        np.testing.assert_allclose(values.grad.cpu(), reference_values.grad, atol=tolerance, rtol=tolerance)
        self.assertEqual(actual.device.type, device)

    def test_cpu_matches_pennylane_outputs_and_gradients(self):
        self.compare('cpu', torch.float64)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_matches_pennylane_outputs_and_gradients(self):
        self.compare('cuda', torch.float32)


if __name__ == '__main__':
    unittest.main()
