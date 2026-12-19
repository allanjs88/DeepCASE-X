import tempfile
import unittest
from pathlib import Path

import torch
from deepcase_x.auth_only import prepare
from deepcase_x.exp6_data import batches, pack, vocabulary
from torch_geometric.data import Batch


class FullCoverage(unittest.TestCase):
    def test_matches_original_graphs(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "auth"
            file.write_text(
                "".join(
                    f"{t},U,U,{a},{b},X,Network,LogOn,{result}\n"
                    for t, a, b, result in [
                        (1, "A", "C", "Success"),
                        (2, "A", "B", "Fail"),
                        (2, "A", "B", "Success"),
                        (3, "D", "B", "Success"),
                        (4, "B", "A", "Success"),
                        (5, "C", "A", "Success"),
                    ]
                )
            )
            pools, vocab, _, _ = prepare(file, [2, 1, 1, 1], None, 7)
            graphs = [g for pool in pools for _, _, g in pool]
            data = pack(file, 0, 0, len(graphs), vocab)
            for i, actual in enumerate(batches(data, len(vocab), 4)):
                expected = Batch.from_data_list(graphs[i * 4 : i * 4 + 4])
                for field in (
                    "sequence",
                    "lengths",
                    "x",
                    "edge_index",
                    "target_index",
                    "target_attr",
                    "y",
                ):
                    torch.testing.assert_close(actual[field], expected[field])
            limited = next(batches(data, 3, 6))
            self.assertEqual(limited.y.tolist(), [2, 1, 2, 2, 2, 2])
            self.assertLess(int(limited.sequence.max()), 3)

    def test_cutoff(self):
        v = vocabulary([("1", "a"), ("59", "b"), ("60", "c")], 1)
        self.assertEqual(v, {"<PAD>": 0, "<UNK>": 1, "a": 2, "b": 3})
