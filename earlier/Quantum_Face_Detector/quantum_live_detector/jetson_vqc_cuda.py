"""CUDA state-vector implementation compatible with the trained PennyLane VQC."""

import torch


class JetsonCudaVQC(torch.nn.Module):
    """Eight-qubit AngleEmbedding + StronglyEntanglingLayers + MLP head."""

    def __init__(self, layers=3):
        super().__init__()
        self.layers = layers
        self.weights = torch.nn.Parameter(torch.zeros(layers, 8, 3))
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(8, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 2),
        )
        indices = torch.arange(256, dtype=torch.long)
        permutations = []
        for layer in range(layers):
            distance = layer + 1
            for control in range(8):
                target = (control + distance) % 8
                control_bit = (indices >> (7 - control)) & 1
                permutations.append(indices ^ (control_bit << (7 - target)))
        self.register_buffer("cnot_permutations", torch.stack(permutations), persistent=False)

    @staticmethod
    def _apply_gate(state, matrix, wire):
        moved = state.reshape([len(state)] + [2] * 8).movedim(wire + 1, -1)
        shape = moved.shape
        pairs = moved.reshape(len(state), -1, 2)
        result = torch.matmul(pairs, matrix.transpose(-1, -2))
        return result.reshape(shape).movedim(-1, wire + 1).reshape(len(state), 256)

    @staticmethod
    def _rx(angle):
        cosine, sine = torch.cos(angle / 2), torch.sin(angle / 2)
        return torch.stack(
            (
                torch.stack((cosine, -1j * sine), dim=-1),
                torch.stack((-1j * sine, cosine), dim=-1),
            ),
            dim=-2,
        )

    @staticmethod
    def _rot(phi, theta, omega):
        cosine, sine = torch.cos(theta / 2), torch.sin(theta / 2)
        return torch.stack(
            (
                torch.stack(
                    (
                        torch.exp(-0.5j * (phi + omega)) * cosine,
                        -torch.exp(0.5j * (phi - omega)) * sine,
                    )
                ),
                torch.stack(
                    (
                        torch.exp(-0.5j * (phi - omega)) * sine,
                        torch.exp(0.5j * (phi + omega)) * cosine,
                    )
                ),
            )
        )

    def forward(self, inputs):
        if inputs.ndim != 2 or inputs.shape[1] != 8:
            raise ValueError("Expected a batch of eight quantum angles")
        state = torch.zeros(len(inputs), 256, dtype=torch.complex64, device=inputs.device)
        state[:, 0] = 1
        for wire in range(8):
            state = self._apply_gate(state, self._rx(inputs[:, wire]), wire)
        for layer in range(self.layers):
            for wire in range(8):
                state = self._apply_gate(state, self._rot(*self.weights[layer, wire]), wire)
            for wire in range(8):
                state = state[:, self.cnot_permutations[layer * 8 + wire]]
        probabilities = state.abs().square()
        indices = torch.arange(256, device=inputs.device)
        expectations = []
        for wire in range(8):
            bit = ((indices >> (7 - wire)) & 1).to(probabilities.dtype)
            expectations.append((probabilities * (1 - 2 * bit)).sum(dim=1))
        return self.fc(torch.stack(expectations, dim=1))


def load_trained_vqc(checkpoint, device):
    raw = torch.load(checkpoint, map_location=device)
    translated = {
        "weights": raw["qlayer.weights"],
        "fc.0.weight": raw["fc.0.weight"],
        "fc.0.bias": raw["fc.0.bias"],
        "fc.2.weight": raw["fc.2.weight"],
        "fc.2.bias": raw["fc.2.bias"],
    }
    model = JetsonCudaVQC().to(device)
    model.load_state_dict(translated)
    model.eval()
    return model
