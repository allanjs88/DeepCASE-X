import tempfile
import unittest
from pathlib import Path

from deepcase_x.auth_only import prepare


class FullWindow(unittest.TestCase):
    def test_selected_interval_preserves_all_rows_and_source_lines(self):
        with tempfile.TemporaryDirectory() as folder:
            auth = Path(folder) / "auth.txt"
            auth.write_text(
                "".join(
                    f"{t},U,U,A,B,{method},Network,LogOn,Success\n"
                    for t, method in [
                        (1, "early"),
                        (10, "fit"),
                        (10, "fit"),
                        (11, "fit"),
                        (12, "other"),
                        (13, "other"),
                        (14, "other"),
                        (15, "other"),
                        (16, "other"),
                        (17, "other"),
                        (18, "late"),
                    ]
                )
            )
            pools, vocab, counts, start = prepare(
                auth, [2, 2, 2, 2], None, 7, start_at=10
            )
            self.assertEqual(start, 10)
            self.assertEqual(counts, [3, 2, 2, 2])
            self.assertEqual(
                [line for pool in pools for line, _, _ in pool], list(range(2, 11))
            )
            self.assertEqual(len(vocab), 3)
            self.assertEqual(pools[0][0][2].lengths.sum().item(), 0)
            self.assertTrue(pools[1][0][1]["unseen"])
