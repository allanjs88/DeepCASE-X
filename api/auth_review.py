"""Read a completed, unlabeled auth run without loading model or graph files."""

import csv
import json
import math
from collections import Counter
from functools import lru_cache

from fastapi import APIRouter, HTTPException, Query


@lru_cache(maxsize=1)
def load(root, stamps):
    report = json.loads((root / "report.json").read_text())
    training = json.loads((root / "training/training.json").read_text())
    groups = Counter()
    rows = []
    with (root / "events.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            row["flagged"] = {"True": True, "False": False}[row["flagged"]]
            row["unseen"] = {"True": True, "False": False}[row["unseen"]]
            row["cluster"] = int(row["cluster"]) if row["cluster"] else None
            row["nll"] = float(row["nll"])
            row["timestamp"] = int(row["timestamp"])
            row["input_line"] = int(row["input_line"])
            if not math.isfinite(row["nll"]) or row["flagged"] != (
                row["cluster"] is not None
            ):
                raise ValueError("Invalid decision")
            if row["flagged"]:
                groups[row["cluster"]] += 1
            rows.append(row)
    expected = {int(k): v for k, v in report["cluster_sizes"].items()}
    if (
        len(rows) != report["evaluated"]
        or groups.total() != report["flagged"]
        or groups.pop(-1, 0) != report["noise"]
        or groups != expected
    ):
        raise ValueError("Event counts differ from report")
    summary = {
        k: report[k]
        for k in (
            "evaluated",
            "flagged",
            "threshold",
            "noise",
            "silhouette",
            "flag_rate",
            "calibration_rate",
            "mean_nll",
        )
    }
    summary.update(
        run=root.name,
        experiment="auth-only",
        experiment_name="EXP-2-Auth-Only",
        device=training["parameters"]["device"],
        best_epoch=training["best_epoch"],
        history=training["history"],
        cluster_count=len(groups),
    )
    return summary, rows, groups


def router(root):
    routes = APIRouter()

    def read():
        try:
            return load(
                root,
                tuple(
                    (root / p).stat().st_mtime_ns
                    for p in ("report.json", "training/training.json", "events.csv")
                ),
            )
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
            raise HTTPException(
                503,
                "Check DEEPCASE_TRAINING_DIR for matching report.json, training/training.json and events.csv.",
            ) from error

    @routes.get("/api/ready")
    def ready():
        summary, _, _ = read()
        return {"status": "ready", "experiment": "auth-only", "run": summary["run"]}

    @routes.get("/api/training")
    @routes.get("/api/training/summary")
    def summary():
        return read()[0]

    @routes.get("/api/training/clusters")
    def clusters():
        info, _, counts = read()
        return dict(
            groups=[dict(id=k, count=v) for k, v in counts.most_common()],
            noise=info["noise"],
        )

    @routes.get("/api/training/events")
    @routes.get("/api/training/clusters/{cluster_id}/events")
    def events(
        cluster_id: int | None = None,
        flagged: bool | None = None,
        search: str = Query("", max_length=100),
        offset: int = Query(0, ge=0),
        limit: int = Query(25, ge=1, le=100),
    ):
        _, rows, _ = read()
        query = search.strip().lower()
        matches = [
            r
            for r in rows
            if (cluster_id is None or r["cluster"] == cluster_id)
            and (flagged is None or r["flagged"] == flagged)
            and (
                not query
                or any(
                    query in str(r[k]).lower()
                    for k in ("input_line", "user", "source", "destination", "category")
                )
            )
        ]
        return dict(total=len(matches), items=matches[offset : offset + limit])

    @routes.get("/api/training/connections")
    def connections(cluster_id: int | None = None, flagged: bool | None = None):
        _, rows, _ = read()
        counts = Counter(
            (r["source"], r["destination"])
            for r in rows
            if (cluster_id is None or r["cluster"] == cluster_id)
            and (flagged is None or r["flagged"] == flagged)
        )
        return dict(
            items=[
                dict(source=a, destination=b, count=n)
                for (a, b), n in counts.most_common(8)
            ]
        )

    return routes
