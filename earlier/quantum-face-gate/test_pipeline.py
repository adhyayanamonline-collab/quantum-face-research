"""Functional tests on artificial images; these do not measure face accuracy."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
from sklearn.decomposition import PCA
import torch

from quantum_gate import QuantumGate, pixels, to_angles
from train import split_data, train
from prepare_wider import annotations, overlaps, prepare


class PipelineTest(unittest.TestCase):
    def test_preprocessing_and_angle_mapping(self):
        image = np.arange(128*128, dtype=np.uint8).reshape(128, 128)
        vector = pixels(image)
        self.assertEqual(vector.shape, (16384,))
        self.assertTrue(np.isfinite(vector).all())
        self.assertTrue(0 <= vector.min() <= vector.max() <= 1)
        rng = np.random.default_rng(3)
        x = rng.random((12, 16384), dtype=np.float32)
        pca = PCA(8, svd_solver="randomized", random_state=3).fit(x)
        lo, hi = pca.transform(x).min(), pca.transform(x).max()
        np.testing.assert_allclose(to_angles(x, pca.mean_, pca.components_, lo, hi),
                                   (pca.transform(x)-lo)/(hi-lo)*2*np.pi, atol=2e-5)
        with self.assertRaises(ValueError):
            to_angles(x, pca.mean_, pca.components_, 1, 1)

    def test_grouped_split(self):
        groups = np.repeat(np.arange(20), 2)
        y = np.tile([0, 1], 20)
        train_ids, heldout_ids = split_data(y, groups, 42)
        self.assertFalse(set(groups[train_ids]) & set(groups[heldout_ids]))

    def test_wider_parser_and_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.txt"
            path.write_text("event/a.jpg\n0\n0 0 0 0 0 0 0 0 0 0\nevent/b.jpg\n1\n10 20 40 50 0 0 0 0 0 0\n")
            rows = list(annotations(path))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0][1], [])
            self.assertTrue(overlaps((0, 0, 20, 20), rows[1][1]))
            self.assertFalse(overlaps((100, 100, 20, 20), rows[1][1]))

    def test_wider_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images" / "event").mkdir(parents=True)
            image = np.random.default_rng(4).integers(0, 256, (400, 400, 3), dtype=np.uint8)
            cv2.imwrite(str(root / "images" / "event" / "a.jpg"), image)
            path = root / "annotations.txt"
            path.write_text("event/a.jpg\n1\n10 10 50 50 0 0 0 0 0 0\n")
            prepare(argparse.Namespace(images=root / "images", annotations=path, output=root / "crops", limit=1))
            positive = list((root / "crops" / "faces").glob("*.jpg"))
            negative = list((root / "crops" / "nonfaces").glob("*.jpg"))
            self.assertEqual(len(positive), 1)
            self.assertEqual(len(negative), 1)
            self.assertEqual(positive[0].stem.split("__")[0], negative[0].stem.split("__")[0])
            self.assertEqual(cv2.imread(str(positive[0])).shape[:2], (50, 50))

    def test_gate_controls_recognition(self):
        from infer import process
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        class Gate:
            def __init__(self, probability):
                self.probability = lambda crop: probability
        class Engine:
            calls = 0
            def detect(self, image):
                return image, [np.array([10, 10, 50, 50])]
            def align(self, image, face):
                return image[10:60, 10:60]
            def embed(self, images):
                self.calls += 1
                return [np.array([1.0, 0.0])]
        engine = Engine()
        people = {"Alice": np.array([[1.0, 0.0]])}
        _, rejected = process(frame, Gate(0.2), None, engine, people)
        self.assertEqual(engine.calls, 0)
        self.assertFalse(rejected["candidates"][0]["accepted"])
        _, accepted = process(frame, Gate(0.8), None, engine, people)
        self.assertEqual(engine.calls, 1)
        self.assertEqual(accepted["candidates"][0]["name"], "Alice")
        self.assertFalse(frame.any(), "Annotation must not modify the input frame")

    def test_training_reload_and_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(10)
            for label, folder in enumerate(("nonfaces", "faces")):
                (root / folder).mkdir()
                for index in range(12):
                    image = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)
                    cv2.imwrite(str(root / folder / f"source{label}_{index}.png"), image)
            bundle = root / "model"
            train(argparse.Namespace(data=root, output=bundle, crops=True, epochs=1,
                                     batch_size=8, limit=0, seed=42))
            gate = QuantumGate(bundle)
            patch = root / "faces" / "source1_0.png"
            probability = gate.probability(cv2.imread(str(patch)))
            self.assertTrue(0 <= probability <= 1)
            second = QuantumGate(bundle)
            self.assertAlmostEqual(probability, second.probability(cv2.imread(str(patch))), places=7)
            result = subprocess.run([sys.executable, str(Path(__file__).with_name("infer.py")),
                                     "--bundle", str(bundle), "--patch", str(patch)],
                                    capture_output=True, text=True, check=True)
            self.assertAlmostEqual(probability, json.loads(result.stdout)["face_probability"], places=7)
            with (bundle / "split.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertFalse({r["group"] for r in rows if r["split"] == "train"} &
                             {r["group"] for r in rows if r["split"] == "heldout"})
            with self.assertRaisesRegex(ValueError, "Output already exists"):
                train(argparse.Namespace(data=root, output=bundle, crops=True, epochs=1,
                                         batch_size=8, limit=0, seed=42))
            state = torch.load(bundle / "weights.pt", weights_only=True)
            self.assertEqual(tuple(state["qlayer.weights"].shape), (3, 8, 3))


if __name__ == "__main__":
    unittest.main()
