import tempfile
import unittest
from pathlib import Path

import numpy as np
from deepcase_x.auth_only import prepare, review


class AuthOnlyTests(unittest.TestCase):
    def test_causal_history_and_frozen_vocabulary(self):
        with tempfile.TemporaryDirectory() as tmp:
            auth = Path(tmp) / "auth.txt"
            auth.write_text(
                "".join(
                    f"{t},U,U,A,B,{method},Network,LogOn,Success\n"
                    for t, method in [(1, "X"), (1, "X"), (2, "Y"), (3, "Y"), (4, "Z")]
                )
            )
            pools, vocab, counts, _ = prepare(auth, [1] * 4, 10, 7)
            self.assertEqual(counts, [2, 1, 1, 1])
            self.assertEqual(len(vocab), 3)
            self.assertEqual(pools[0][1][2].lengths.sum().item(), 0)
            self.assertEqual(pools[1][0][2].lengths.sum().item(), 2)
            self.assertEqual(pools[3][0][2].y.item(), 1)

    def test_ties_and_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool = [(i, {"unseen": False}, None) for i in range(4)]
            vectors = np.array([[0.0], [0.0], [0.0], [2.0]])
            report = review(
                pool, np.array([1.0, 2.0, 2.0, 3.0]), vectors, 1.0, 0.5, 2, Path(tmp)
            )
            self.assertEqual(report["flagged"], 3)
            self.assertEqual(report["cluster_sizes"], {0: 2})
            self.assertEqual(report["noise"], 1)
