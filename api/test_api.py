import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import main


class ResultsApiTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        fields = [
            "source_user",
            "source_computer",
            "destination_computer",
            "outcome",
            "input_line",
            "timestamp",
            "event_category_id",
            "redteam_match_for_evaluation",
            "alert",
            "novelty_score",
        ]
        with (self.root / "predictions.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            for i, (outcome, label, alert) in enumerate(
                [("TP", 1, 1), ("FN", 1, 0), ("FP", 0, 1), ("TN", 0, 0)]
            ):
                writer.writerow(
                    [
                        "U",
                        "A",
                        "B",
                        outcome,
                        i + 1,
                        100 + i,
                        2,
                        label,
                        alert,
                        10 if alert else 1,
                    ]
                )
        self.patch = patch.object(main, "RESULTS", self.root)
        self.patch.start()
        main.read_rows.cache_clear()
        self.client = TestClient(main.app)

    def tearDown(self):
        self.client.close()
        self.patch.stop()
        self.temp.cleanup()

    def test_summary_filters_pagination_and_detail(self):
        summary = self.client.get("/api/summary").json()
        self.assertEqual(summary["events"], 4)
        self.assertEqual(summary["precision"], 0.5)
        self.assertEqual(summary["f1"], 0.5)
        self.assertEqual(
            self.client.get("/api/events?outcome=FN").json()["items"][0]["input_line"],
            2,
        )
        self.assertEqual(
            self.client.get("/api/events?offset=2&limit=1").json()["items"][0][
                "outcome"
            ],
            "FP",
        )
        self.assertEqual(
            self.client.get("/api/events?search=missing").json()["total"], 0
        )
        self.assertEqual(self.client.get("/api/events/1").json()["outcome"], "TP")
        self.assertEqual(self.client.get("/api/events/99").status_code, 404)
        self.assertEqual(
            self.client.get("/api/events?outcome=invalid").status_code, 422
        )
        self.assertEqual(self.client.get("/api/events?limit=1000").status_code, 422)
        self.assertEqual(
            self.client.get("/api/connections").json()["items"][0]["count"], 4
        )

    def test_missing_data(self):
        (self.root / "predictions.csv").unlink()
        self.assertEqual(self.client.get("/api/summary").status_code, 503)


class ClusterApiTest(unittest.TestCase):
    def test_clusters_and_members(self):
        import json

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fields = [
                "input_line",
                "timestamp",
                "source_user",
                "source_computer",
                "destination_computer",
                "event_category_id",
                "redteam_match_for_evaluation",
                "cluster_id",
                "confidence",
                "context_tokens",
                "attention",
            ]
            with (root / "clusters.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                writer.writerow(
                    [1, 100, "U", "A", "B", 2, 1, 0, 0.8, "[2, 0]", "[0.9, 0.1]"]
                )
                writer.writerow(
                    [2, 101, "U", "A", "C", 2, 0, -1, 0.1, "[2, 0]", "[0.8, 0.2]"]
                )
            (root / "clusters.json").write_text(
                json.dumps(
                    {
                        "eps": 0.1,
                        "min_samples": 5,
                        "confidence_threshold": 0.2,
                        "iterations": 100,
                        "smoke_run": False,
                        "note": "test",
                    }
                )
            )
            with patch.object(main, "CLUSTERS", root), TestClient(main.app) as client:
                main.read_clusters.cache_clear()
                summary = client.get("/api/clusters").json()
                self.assertEqual(summary["cluster_count"], 1)
                self.assertEqual(summary["unclustered"], 1)
                self.assertEqual(summary["redteam_matches"], 1)
                member = client.get("/api/clusters/0/events").json()["items"][0]
                self.assertEqual(member["attention"], [0.9, 0.1])
                self.assertEqual(
                    client.get("/api/clusters/-1/events").json()["total"], 1
                )
                self.assertEqual(
                    client.get("/api/clusters/0/events?search=missing").json()["total"],
                    0,
                )
                self.assertEqual(client.get("/api/clusters/99/events").status_code, 404)
                self.assertEqual(
                    client.get("/api/clusters/0/events?offset=-1").status_code, 422
                )
                (root / "clusters.csv").unlink()
                self.assertEqual(client.get("/api/clusters").status_code, 503)


class GraphApiTest(unittest.TestCase):
    def test_graph_lookup_and_missing_export(self):
        import json

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph = {
                "input_line": 42,
                "nodes": [{"id": 0, "tokens": [2, 0]}],
                "edges": [],
            }
            (root / "graph_views.json").write_text(
                json.dumps({"graphs": {"42": graph}, "vocabulary": {"2": "example"}})
            )
            with patch.object(main, "CLUSTERS", root), TestClient(main.app) as client:
                main.read_graph_views.cache_clear()
                response = client.get("/api/graphs/42")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["nodes"][0]["tokens"], [2, 0])
                self.assertEqual(response.json()["vocabulary"]["2"], "example")
                self.assertEqual(client.get("/api/graphs/43").status_code, 404)
                (root / "graph_views.json").unlink()
                self.assertEqual(client.get("/api/graphs/42").status_code, 503)


class HealthTest(unittest.TestCase):
    def test_liveness_does_not_require_baseline_artifacts(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(main, "RESULTS", Path(temp)),
            TestClient(main.app) as client,
        ):
            self.assertEqual(client.get("/api/health").json(), {"status": "ok"})

    def test_missing_hybrid_is_not_ready(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(main, "CLUSTERS", Path(temp)),
            TestClient(main.app) as client,
        ):
            self.assertEqual(client.get("/api/ready").status_code, 503)


if __name__ == "__main__":
    unittest.main()
