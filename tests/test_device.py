"""Device routing, portable state, and optional CUDA integration checks."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from deepcase_x.device import resolve_device, cpu_state_dict
from deepcase_x.baselines.gnn_exp1.model import DeepCASE, score
from deepcase_x.baselines.gnn_exp1.interpreter import representations
from deepcase_x.preprocessing.dataset import GraphDataset
from deepcase_x.training.train import train
from deepcase_x.interpreter.cluster import cluster
from tests.test_hybrid import graph
from tests.test_pipeline import fixture


class DeviceTest(unittest.TestCase):
    def test_unavailable_cuda_is_explicit(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(resolve_device("auto").type, "cpu")
            with self.assertRaisesRegex(RuntimeError, "CUDA was requested"):
                resolve_device("cuda")
        with self.assertRaises(ValueError):
            resolve_device("invalid")

    def run_baseline(self, device):
        torch.set_num_threads(1)
        dataset = GraphDataset([graph() for _ in range(4)], 10)
        model = DeepCASE(4, device=device).fit(dataset, dataset, epochs=1, batch_size=2)
        self.assertEqual(next(model.network.parameters()).device.type, device)
        self.assertTrue(np.isfinite(score(model.network, dataset, 2)).all())
        embeddings, categories = representations(model.network, dataset, 2)
        self.assertEqual(embeddings.shape[0], 4)
        self.assertEqual(categories.tolist(), [2] * 4)
        state = cpu_state_dict(model.network)
        self.assertTrue(all(t.device.type == "cpu" for t in state.values()))
        first = next(iter(state))
        snapshot = state[first].clone()
        with torch.no_grad():
            model.network.state_dict()[first].add_(1)
        self.assertTrue(torch.equal(snapshot, state[first]))

    def test_baseline_cpu(self):
        self.run_baseline("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA-enabled PyTorch/GPU required")
    def test_baseline_cuda(self):
        self.run_baseline("cuda")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA-enabled PyTorch/GPU required")
    def test_hybrid_cuda_training_and_attention(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / "graphs.pt")
            report = train(root / "graphs.pt", root / "train", epochs=1, device="cuda")
            self.assertEqual(report["parameters"]["device"], "cuda")
            checkpoint = torch.load(root / "train/model.pt", weights_only=False)
            self.assertTrue(
                all(t.device.type == "cpu" for t in checkpoint["state_dict"].values())
            )
            report = cluster(
                root / "graphs.pt",
                root / "train/model.pt",
                root / "review",
                iterations=2,
                confidence=0,
                min_samples=2,
                device="cuda",
            )
            self.assertEqual(report["device"], "cuda")
            with np.load(root / "review/attention.npz") as data:
                self.assertTrue(np.isfinite(data["attention"]).all())
                np.testing.assert_allclose(data["attention"].sum(1), 1, atol=1e-5)
