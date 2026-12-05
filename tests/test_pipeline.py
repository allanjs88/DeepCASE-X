"""Exercise the separated stages, provenance, and frozen-weight review contract."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch
from deepcase_x.artifacts import sha256
from deepcase_x.interpreter.cluster import cluster
from deepcase_x.training.train import train

from tests.test_hybrid import graph


def fixture(path):
    sample = graph()
    sample.edge_weight = torch.ones(1)
    sample.edge_attr = torch.zeros(1, 4)
    records = [
        {
            "input_line": i + 1,
            "timestamp": 100 + i,
            "source_user": "U",
            "source_computer": "A",
            "destination_computer": "B",
            "event_category_id": 2,
            "redteam_match_for_evaluation": i % 2,
        }
        for i in range(4)
    ]
    cache = {
        "fit": [(i, i, copy.deepcopy(sample)) for i in range(4)],
        "calibration": [(i, 10 + i, copy.deepcopy(sample)) for i in range(2)],
        "test": [copy.deepcopy(sample) for _ in records],
        "records": records,
        "vocabulary": {"<PAD>": 0, "<UNK>": 1, "A": 2, "B": 3},
    }
    torch.save(cache, path)
    return cache


class PipelineTest(unittest.TestCase):
    def test_training_and_review_are_independent_and_reproducible(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = fixture(root / "graphs.pt")
            report = train(
                root / "graphs.pt", root / "train", epochs=1, limit=2, threads=1
            )
            self.assertFalse((root / "train/clusters.csv").exists())
            checkpoint = root / "train/model.pt"
            before = sha256(checkpoint)
            review = cluster(
                root / "graphs.pt",
                checkpoint,
                root / "review",
                iterations=1,
                confidence=0,
                min_samples=2,
                threads=1,
                device="cpu",
                development_end=102,
            )
            self.assertEqual(review["events"], 3)
            self.assertTrue(review["smoke_run"])
            self.assertEqual(sha256(checkpoint), before)
            self.assertEqual(sha256(root / "review/model.pt"), before)
            self.assertTrue((root / "review/COMPLETE").exists())
            graphs = json.loads((root / "review/graph_views.json").read_text())
            self.assertEqual(set(graphs["graphs"]), {"1", "2", "3"})
            # Red Team labels must not influence training or cluster membership.
            for record in cache["records"]:
                record["redteam_match_for_evaluation"] = (
                    1 - record["redteam_match_for_evaluation"]
                )
            torch.save(cache, root / "relabeled.pt")
            second = train(
                root / "relabeled.pt", root / "train2", epochs=1, limit=2, threads=1
            )
            self.assertEqual(report["history"], second["history"])
            a = torch.load(checkpoint, weights_only=False)["state_dict"]
            b = torch.load(root / "train2/model.pt", weights_only=False)["state_dict"]
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
            other = cluster(
                root / "relabeled.pt",
                checkpoint,
                root / "review2",
                iterations=1,
                confidence=0,
                min_samples=2,
                threads=1,
                device="cpu",
                development_end=102,
            )
            import numpy as np

            with (
                np.load(root / "review/attention.npz") as left,
                np.load(root / "review2/attention.npz") as right,
            ):
                np.testing.assert_array_equal(left["cluster_ids"], right["cluster_ids"])
            self.assertEqual(other["events"], 3)
            with self.assertRaises(FileExistsError):
                train(root / "graphs.pt", root / "train", epochs=1)
            with self.assertRaises(FileExistsError):
                cluster(root / "graphs.pt", checkpoint, root / "review")
            with self.assertRaisesRegex(ValueError, "No events"):
                cluster(
                    root / "graphs.pt", checkpoint, root / "empty", development_end=0
                )
            cache["vocabulary"]["B"] = 4
            torch.save(cache, root / "bad.pt")
            with self.assertRaisesRegex(ValueError, "vocabulary mismatch"):
                cluster(root / "bad.pt", checkpoint, root / "bad-review")
            self.assertFalse((root / "bad-review").exists())


if __name__ == "__main__":
    unittest.main()
