"""Verify evaluation graph extraction on a tiny raw authentication log."""

import tempfile
import unittest
from pathlib import Path

import torch

from deepcase_x.baselines.gnn_exp1.evaluate import build_graphs


class EvaluationGraphTest(unittest.TestCase):
    def test_boundaries_same_timestamp_and_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            timestamps = [299, 300, 301, 600, 600, 601, 902]
            auth = root / "auth.txt"
            auth.write_text(
                "".join(
                    f"{t},U,U,A,{('B' if t < 600 else 'C')},NTLM,Network,LogOn,Success\n"
                    for t in timestamps
                )
            )
            redteam = root / "redteam.txt"
            redteam.write_text("600,U,A,C\n")
            records = [
                {
                    "input_line": str(i + 1),
                    "timestamp": str(t),
                    "source_user": "U",
                    "source_computer": "A",
                    "destination_computer": "C",
                    "event_category_id": "2",
                    "redteam_match_for_evaluation": str(int(t == 600)),
                }
                for i, t in enumerate(timestamps)
                if t >= 600
            ]
            vocab = {"<PAD>": 0, "<UNK>": 1, "NTLM|Network|LogOn|Success|0": 2}
            graphs, labels, stats = build_graphs(auth, redteam, records, vocab, root)
            a, b, c, d = graphs
            self.assertEqual(a.edge_weight.tolist(), [2.0])
            self.assertTrue(torch.equal(a.sequence, b.sequence))
            self.assertEqual(a.target_attr.tolist(), [[0.0] * 4])
            self.assertGreater(float(c.target_attr[0, 0]), 0)
            self.assertEqual(d.edge_index.numel(), 0)
            self.assertEqual(labels.tolist(), [1, 1, 0, 0])
            self.assertEqual(stats["physical_rows"], 7)


if __name__ == "__main__":
    unittest.main()
