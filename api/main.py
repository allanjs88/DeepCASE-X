"""Serve saved evaluation decisions. Never load weights or run training."""

import csv
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query

app = FastAPI(title="DeepCASE results", version="1.0.0")
ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(
    os.environ.get(
        "DEEPCASE_RESULTS_DIR", ROOT / "experiments/runs/baseline-gnn-exp1/evaluation"
    )
)
LABELS = {
    "TP": "Detected attacks",
    "FN": "Missed attacks",
    "FP": "False alerts",
    "TN": "Nonmatches without alerts",
}


@lru_cache(maxsize=1)
def read_rows(path: str, mtime: int, size: int):
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = []
    for row in rows:
        event = {
            k: row[k]
            for k in (
                "source_user",
                "source_computer",
                "destination_computer",
                "outcome",
            )
        }
        for key in (
            "input_line",
            "timestamp",
            "event_category_id",
            "redteam_match_for_evaluation",
            "alert",
        ):
            event[key] = int(row[key])
        event["novelty_score"] = float(row["novelty_score"])
        expected = (
            ("TP" if event["alert"] else "FN")
            if event["redteam_match_for_evaluation"]
            else ("FP" if event["alert"] else "TN")
        )
        if event["outcome"] != expected:
            raise ValueError("Inconsistent outcome")
        result.append(event)
    return result


def rows():
    path = RESULTS / "predictions.csv"
    try:
        stat = path.stat()
        return read_rows(str(path), stat.st_mtime_ns, stat.st_size)
    except FileNotFoundError:
        raise HTTPException(
            503, "No predictions.csv found. Configure DEEPCASE_RESULTS_DIR."
        )
    except (ValueError, KeyError):
        raise HTTPException(503, "The prediction file has invalid or missing fields.")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/summary")
def summary():
    data = rows()
    counts = Counter(r["outcome"] for r in data)
    tp, fp, fn, tn = (counts[k] for k in ("TP", "FP", "FN", "TN"))
    ratio = lambda a, b: a / b if b else 0
    return {
        "events": len(data),
        "alerts": tp + fp,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_alert_rate": ratio(fp, fp + tn),
        "groups": [
            {"id": key, "label": value, "count": counts[key]}
            for key, value in LABELS.items()
        ],
        "note": "Outcome groups, not learned clusters. Red Team labels evaluate decisions; a nonmatch is not confirmed benign.",
    }


@app.get("/api/events")
def events(
    outcome: Literal["TP", "FN", "FP", "TN"] | None = None,
    search: str = Query("", max_length=100),
    offset: int = Query(0, ge=0),
    limit: int = Query(25, ge=1, le=100),
):
    query = search.strip().lower()
    filtered = [
        r
        for r in rows()
        if (not outcome or r["outcome"] == outcome)
        and (
            not query
            or any(
                query in str(r[k]).lower()
                for k in (
                    "source_user",
                    "source_computer",
                    "destination_computer",
                    "input_line",
                )
            )
        )
    ]
    return {"total": len(filtered), "items": filtered[offset : offset + limit]}


@app.get("/api/events/{input_line}")
def event(input_line: int):
    for item in rows():
        if item["input_line"] == input_line:
            return item
    raise HTTPException(404, "Event not found")


@app.get("/api/connections")
def connections(outcome: Literal["TP", "FN", "FP", "TN"] | None = None):
    counts = Counter(
        (r["source_computer"], r["destination_computer"])
        for r in rows()
        if not outcome or r["outcome"] == outcome
    )
    return {
        "items": [
            {"source": a, "destination": b, "count": n}
            for (a, b), n in counts.most_common(8)
        ],
        "description": "Top target host pairs by event count; these are not historical model-input graph edges.",
    }


# The hybrid's actual interpreter clusters are a separate data product from
# the preserved nearest-neighbor experiment's TP/FN/FP/TN outcome groups.
CLUSTERS = Path(
    os.environ.get("DEEPCASE_CLUSTERS_DIR", ROOT / "experiments/runs/hybrid")
)


@lru_cache(maxsize=1)
def read_clusters(path: str, mtime: int, size: int):
    import json

    with Path(path).open(newline="") as stream:
        data = list(csv.DictReader(stream))
    for item in data:
        for key in (
            "input_line",
            "timestamp",
            "event_category_id",
            "redteam_match_for_evaluation",
            "cluster_id",
        ):
            item[key] = int(item[key])
        item["confidence"] = float(item["confidence"])
        item["context_tokens"] = json.loads(item["context_tokens"])
        item["attention"] = json.loads(item["attention"])
    return data


def cluster_rows():
    path = CLUSTERS / "clusters.csv"
    try:
        stat = path.stat()
        return read_clusters(str(path), stat.st_mtime_ns, stat.st_size)
    except FileNotFoundError:
        available = sorted(
            directory.name
            for directory in (ROOT / "experiments/runs").glob("*")
            if (directory / "clusters.csv").is_file()
            and (directory / "clusters.json").is_file()
        )
        raise HTTPException(
            503,
            f"Cluster file not found: {path}. "
            "Set DEEPCASE_CLUSTERS_DIR to a completed run and restart the API. "
            f"Available runs: {', '.join(available) or 'none'}. "
            "Retraining is unnecessary when a completed run already exists.",
        )
    except (ValueError, KeyError):
        raise HTTPException(503, "Invalid hybrid cluster data.")


@app.get("/api/clusters")
def cluster_summary():
    import json

    data = cluster_rows()
    groups = {}
    for row in data:
        key = row["cluster_id"]
        item = groups.setdefault(
            key, {"id": key, "count": 0, "redteam_matches": 0, "categories": set()}
        )
        item["count"] += 1
        item["redteam_matches"] += row["redteam_match_for_evaluation"]
        item["categories"].add(row["event_category_id"])
    for item in groups.values():
        item["categories"] = sorted(item["categories"])
    try:
        meta = json.loads((CLUSTERS / "clusters.json").read_text())
    except (OSError, ValueError):
        raise HTTPException(503, "Hybrid cluster metadata not ready.")
    return {
        "events": len(data),
        "cluster_count": sum(k >= 0 for k in groups),
        "unclustered": groups.get(-1, {}).get("count", 0),
        "redteam_matches": sum(row["redteam_match_for_evaluation"] for row in data),
        "groups": sorted(
            groups.values(), key=lambda g: (g["id"] < 0, -g["count"], g["id"])
        ),
        "eps": meta["eps"],
        "min_samples": meta["min_samples"],
        "confidence_threshold": meta["confidence_threshold"],
        "iterations": meta["iterations"],
        "smoke_run": meta["smoke_run"],
        "note": meta["note"],
    }


@app.get("/api/clusters/{cluster_id}/events")
def cluster_events(
    cluster_id: int,
    search: str = Query("", max_length=100),
    offset: int = Query(0, ge=0),
    limit: int = Query(25, ge=1, le=100),
):
    data = cluster_rows()
    if not any(row["cluster_id"] == cluster_id for row in data):
        raise HTTPException(404, "Cluster not found")
    query = search.strip().lower()
    matched = [
        row
        for row in data
        if row["cluster_id"] == cluster_id
        and (
            not query
            or any(
                query in str(row[k]).lower()
                for k in (
                    "source_user",
                    "source_computer",
                    "destination_computer",
                    "input_line",
                )
            )
        )
    ]
    return {"total": len(matched), "items": matched[offset : offset + limit]}


@lru_cache(maxsize=1)
def read_graph_views(path: str, mtime: int, size: int):
    import json

    return json.loads(Path(path).read_text())


@app.get("/api/graphs/{input_line}")
def event_graph(input_line: int):
    path = CLUSTERS / "graph_views.json"
    try:
        stat = path.stat()
        data = read_graph_views(str(path), stat.st_mtime_ns, stat.st_size)
    except FileNotFoundError:
        raise HTTPException(
            503,
            "Graph export missing for this run. Export its historical graphs before opening the graph explorer.",
        )
    except (ValueError, OSError):
        raise HTTPException(503, "Graph export could not be read.")
    graph = data["graphs"].get(str(input_line))
    if graph is None:
        raise HTTPException(404, "Event graph not found in this run")
    return {**graph, "vocabulary": data["vocabulary"]}


@app.get("/api/ready")
def ready():
    # Readiness is about the primary hybrid review product, not the optional baseline.
    summary = cluster_summary()
    return {"status": "ready", "events": summary["events"]}
