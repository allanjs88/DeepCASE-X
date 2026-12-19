import tempfile
import unittest
from pathlib import Path

from deepcase_x.auth_only import prepare


class ContinuousAuth(unittest.TestCase):
    def test_contiguous_context_and_uncapped_review(self):
        with tempfile.TemporaryDirectory() as folder:
            auth = Path(folder) / "auth.txt"
            times = [1, 2, 3, 4, 5, 5, 6, 7, 8, 9]
            auth.write_text(
                "".join(
                    f"{t},U,U,A,B,{'Y' if t >= 5 else 'X'},Network,LogOn,Success\n"
                    for t in times
                )
            )
            pools, vocab, counts, _ = prepare(
                auth, [2, 2, 2, 2], 1, 7, complete_review=True
            )
            self.assertEqual(counts, [2, 2, 3, 2])
            self.assertEqual(list(map(len, pools)), [1, 1, 3, 2])
            self.assertEqual(len(vocab), 3)
            self.assertEqual(pools[2][0][0], 5)
            self.assertEqual(pools[2][1][2].lengths.sum().item(), 4)
            self.assertTrue(pools[3][0][1]["unseen"])
