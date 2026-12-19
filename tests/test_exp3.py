import tempfile
import unittest
from pathlib import Path

from deepcase_x.exp3 import match, save
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.exp3 import router


def event(line, position, cid=None, status="unmatched", category="x"):
    return {
        "input_line": line,
        "category": category,
        "cluster": cid,
        "status": status,
        "vector": [position, 1 - position],
        "phase": "review" if line < 10 else "future",
    }


class Experiment3(unittest.TestCase):
    def test_abstain(self):
        review = [event(1, 0.2, 0), event(2, 0.28, 1)]
        future = [
            event(10, 0.2),
            event(11, 0.24),
            event(12, 0.2, category="y"),
            event(13, 0.2, status="low-confidence"),
            event(14, 0.9),
        ]
        match(review, future, 0.1)
        self.assertEqual(
            [r["status"] for r in future],
            ["matched", "ambiguous", "unmatched", "low-confidence", "unmatched"],
        )

    def test_freeze_and_propagate(self):
        review = [
            event(1, 0.2, 0, "clustered"),
            event(2, 0.2, 0, "clustered"),
            event(3, 0.8, None, "noise"),
        ]
        future = [event(10, 0.2), event(11, 0.8)]
        match(review, future, 0.1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            save(
                root,
                {
                    "run_id": "r",
                    "run": "test",
                    "experiment": "test",
                    "sampled": [3, 3, 3, 2],
                    "device": "cuda",
                    "best_epoch": 1,
                },
                review,
                future,
            )
            app = FastAPI()
            app.include_router(router(root))
            with TestClient(app, base_url="http://testserver/api/training/") as c:
                body = {
                    "run_id": "r",
                    "revision": 0,
                    "reviewer": "test",
                    "examples": [1],
                    "decision": "low",
                }
                self.assertEqual(c.get("events?phase=future").status_code, 409)
                self.assertEqual(
                    c.post("review", json={**body, "examples": [1, 3]}).status_code, 422
                )
                self.assertEqual(c.post("review", json=body).status_code, 200)
                self.assertEqual(c.post("review", json=body).status_code, 409)
                self.assertEqual(
                    [r["origin"] for r in c.get("events").json()["items"]],
                    ["direct", "inherited", "manual review"],
                )
                self.assertEqual(
                    c.post("freeze", json={"revision": 1, "run_id": "r"}).status_code,
                    200,
                )
                self.assertEqual(
                    c.post("review", json={**body, "revision": 1}).status_code, 409
                )
                self.assertEqual(
                    [r["risk"] for r in c.get("events?phase=future").json()["items"]],
                    [1, None],
                )
