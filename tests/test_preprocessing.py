"""Tiny raw-log check; never reads or writes the real experiment cache."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch

from deepcase_x.preprocessing.dataset import load_data

from deepcase_x.preprocessing.generate_graphs import build_cache


class GraphCacheTest(unittest.TestCase):
    def test_causality_splits_and_no_overwrite(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            auth = root / "auth.txt"
            timestamps = [100, 100, 299, 300, 301, 600, 600, 601, 902, 1000]
            auth.write_text(
                "".join(
                    f"{t},U,U,A,{('B' if t < 600 else 'C')},NTLM,Network,LogOn,Success\n"
                    for t in timestamps
                )
            )
            redteam = root / "redteam.txt"
            redteam.write_text("600,U,A,C\n")
            vocabulary = root / "vocabulary.json"
            vocabulary.write_text(
                json.dumps({"<PAD>": 0, "<UNK>": 1, "NTLM|Network|LogOn|Success|0": 2})
            )
            predictions = root / "predictions.csv"
            fields = [
                "input_line",
                "timestamp",
                "source_user",
                "source_computer",
                "destination_computer",
                "event_category_id",
                "redteam_match_for_evaluation",
            ]
            with predictions.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                for line in range(6, 11):
                    timestamp = timestamps[line - 1]
                    writer.writerow(
                        [line, timestamp, "U", "A", "C", 2, int(timestamp == 600)]
                    )
            arguments = {
                "auth": auth,
                "fit_limit": 2,
                "calibration_limit": 2,
                "fit_end": 300,
                "split_time": 400,
                "development_end": 902,
                "predictions": predictions,
                "vocabulary_path": vocabulary,
                "redteam_path": redteam,
            }
            cache = build_cache(root / "cache", **arguments)
            a, b, c, d = cache["test"]
            self.assertEqual(
                a.edge_weight.tolist(), [2.0]
            )  # t=300 included, 299 excluded
            self.assertTrue(torch.equal(a.sequence, b.sequence))  # Same-time exclusion
            self.assertEqual(a.target_attr.tolist(), [[0.0] * 4])
            self.assertAlmostEqual(
                float(c.target_attr[0, 0]), __import__("math").log1p(2), places=6
            )
            self.assertEqual(d.edge_index.numel(), 0)  # Old history expired
            self.assertEqual(len(cache["records"]), 4)  # Later t=1000 omitted
            self.assertTrue(all(t < 300 for _, t, _ in cache["fit"]))
            self.assertTrue(all(300 <= t < 400 for _, t, _ in cache["calibration"]))
            train, calibration, validation, labels, _ = load_data(
                root / "cache/graphs.pt"
            )
            self.assertEqual((len(train), len(calibration), len(validation)), (2, 2, 4))
            self.assertEqual(labels, [1, 1, 0, 0])
            before = (root / "cache/graphs.pt").read_bytes()
            with self.assertRaises(FileExistsError):
                build_cache(root / "cache", **arguments)
            self.assertEqual(before, (root / "cache/graphs.pt").read_bytes())


if __name__ == "__main__":
    unittest.main()
