import argparse
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import torch

from quantum_gate import MeasurementVQC, QuantumGate
from train import train
from dynamic_quantum import scan, suppress, windows


class QuantumDynamicTest(unittest.TestCase):
    def test_measurement_model_has_only_circuit_weights_and_gradients(self):
        model = MeasurementVQC()
        self.assertEqual(list(dict(model.named_parameters())), ["qlayer.weights"])
        output = model(torch.rand(4, 8))
        self.assertEqual(tuple(output.shape), (4, 2))
        torch.testing.assert_close(output.exp().sum(dim=1), torch.ones(4))
        loss = torch.nn.functional.cross_entropy(output, torch.tensor([0, 1, 0, 1]))
        loss.backward()
        self.assertTrue(torch.isfinite(model.qlayer.weights.grad).all())
        self.assertGreater(float(model.qlayer.weights.grad.abs().sum()), 0)

    def test_windows_cover_edges_and_suppression(self):
        boxes = windows(640, 400)
        self.assertEqual(len(boxes), len(set(boxes)))
        self.assertTrue(any(x+w == 640 for x, y, w, h in boxes))
        self.assertTrue(any(y+h == 400 for x, y, w, h in boxes))
        self.assertTrue(all(0 <= x < x+w <= 640 and 0 <= y < y+h <= 400 for x, y, w, h in boxes))
        self.assertIn((13, 33, 151, 151), windows(178, 218), 'Close-up faces need large centered windows')
        self.assertEqual(len(suppress([(0, 0, 50, 50), (2, 2, 50, 50)], np.array([0.9, 0.8]), 0.5)), 1)

    def test_full_frame_scoring_without_classical_proposals(self):
        class Gate:
            def probabilities(self, crops, batch_size):
                self.count = len(crops)
                scores = np.zeros(len(crops), dtype=np.float32)
                scores[0] = 0.9
                return scores
        gate = Gate()
        frame = np.zeros((100, 160, 3), dtype=np.uint8)
        _, result = scan(frame, gate, 0.5)
        self.assertEqual(gate.count, len(windows(160, 100)))
        self.assertTrue(result["face_detected"])
        self.assertEqual(len(result["faces"]), 1)
        self.assertFalse(frame.any())
        _, result = scan(frame, gate, 0.99)
        self.assertFalse(result["face_detected"])

    def test_measurement_training_and_batch_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(19)
            for label, folder in enumerate(("nonfaces", "faces")):
                (root / folder).mkdir()
                for index in range(16):
                    cv2.imwrite(str(root / folder / f"source{label}_{index}.png"),
                                rng.integers(0, 256, (32, 32, 3), dtype=np.uint8))
            bundle = root / "model"
            train(argparse.Namespace(data=root, output=bundle, crops=True, epochs=1,
                                     batch_size=8, limit=0, seed=42, measurement_head=True))
            gate = QuantumGate(bundle)
            self.assertEqual(gate.metadata["architecture"], "vqc8x3-z1-measurement-v1")
            self.assertGreater(gate.metadata["calibration_count"], 0)
            crops = [cv2.imread(str(root / "faces" / f"source1_{index}.png")) for index in range(3)]
            np.testing.assert_allclose(gate.probabilities(crops, 2),
                                       [gate.probability(crop) for crop in crops], atol=1e-6)
            progress = json.loads((bundle / "progress.json").read_text())
            self.assertEqual(progress["phase"], "Complete")


if __name__ == "__main__":
    unittest.main()
