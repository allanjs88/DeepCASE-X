"""Local experiment monitor and analyst review. No model loading or trainer imports."""

import hashlib
import io
import json
import math
import random
import re
import sqlite3
import zlib
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles

from .exp3 import router

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
FULL = DATA / "exp6-full-20261217"
app = FastAPI(title="DeepCASE experiment monitor")
NAMES = {
    "EXP-3-Semi-Supervised-GNN": 3,
    "EXP-4-Auth-Only-Continuous": 4,
    "EXP-5-Auth-Only-Full-Window": 5,
}


def read(path):
    return json.loads(path.read_text())


def register_reviews():
    bases = {}
    paths = (
        list(DATA.glob("*/report.json"))
        + list((DATA / "monitor-reviews").glob("*/report.json"))
        + list((FULL / "preview").glob("*/report.json"))
    )
    for path in paths:
        d = path.parent
        if not (d / "review.sqlite").exists():
            continue
        report = read(path)
        exp = report.get("experiment")
        source = d
        if d.parent == DATA / "monitor-reviews":
            source = ROOT / report["source"]
            raw = source / (
                "events.csv" if exp == "EXP-2" else "embedding-clusters.json"
            )
            if not raw.is_file():
                continue
            digest = hashlib.sha256(raw.read_bytes()).digest()
            if hashlib.sha256(report["source"].encode() + digest).hexdigest() != d.name:
                continue
        elif d.parent == FULL / "preview":
            source = FULL / d.name
            if (
                exp != "EXP-6" + d.name
                or hashlib.sha256((source / "model.pt").read_bytes()).hexdigest()
                != report["model_sha256"]
            ):
                continue
        elif exp not in NAMES:
            continue
        key = report["run_id"]
        if not re.fullmatch("[a-f0-9]{32}", key):
            continue
        prefix = "/api/runs/" + key
        app.include_router(router(d, exp), prefix=prefix)
        bases[source] = prefix + "/api/training"
    return bases


REVIEWS = register_reviews()


def catalog():
    runs = []
    for file in sorted((ROOT / "experiments/runs").rglob("metrics.json")):
        m = read(file)
        if "history" not in m or "validation_f1" not in m:
            continue
        runs.append(
            {
                "exp": 1,
                "base": REVIEWS.get(file.parent),
                "name": str(file.parent.relative_to(ROOT / "experiments/runs")),
                "history": m["history"],
                "best": m["best_epoch"],
                "metrics": {
                    "Validation precision": m["validation_precision"],
                    "Validation recall": m["validation_recall"],
                    "Validation F1": m["validation_f1"],
                    "Threshold": m["threshold"],
                },
                "groups": [],
            }
        )
    for file in sorted(
        DATA.glob("*/report.json"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        d = file.parent
        r = read(file)
        if "flagged" in r and (d / "events.csv").exists():
            exp = 2
            metrics = {
                "Evaluated": r["evaluated"],
                "Flagged": r["flagged"],
                "Isolated": r["noise"],
                "Silhouette": r["silhouette"],
            }
            groups = [(int(k), v) for k, v in r["cluster_sizes"].items()]
        elif r.get("experiment") in NAMES and (d / "review.sqlite").exists():
            exp = NAMES[r["experiment"]]
            with closing(
                sqlite3.connect((d / "review.sqlite").as_uri() + "?mode=ro", uri=True)
            ) as db:
                groups = db.execute(
                    "SELECT cid,count(*) FROM events WHERE phase='review' AND cid IS NOT NULL GROUP BY cid"
                ).fetchall()
            metrics = {
                "Review events": r["sampled"][2],
                "Clustered": r["review"].get("clustered", 0),
                "Individual referrals": r["sampled"][2]
                - r["review"].get("clustered", 0),
                "Later events": r["sampled"][3],
            }
        else:
            continue
        path = d / "training/training.json"
        t = read(path) if path.exists() else {}
        runs.append(
            {
                "exp": exp,
                "base": REVIEWS.get(d),
                "name": d.name,
                "metrics": metrics,
                "groups": sorted(groups),
                "history": t.get("history", []),
                "best": t.get("best_epoch"),
            }
        )
    return runs


@app.get("/api/archive")
def archive():
    return catalog()


def fit_order(config, epoch):
    order = list(range(0, config["train_seconds"][1] // 60, 5))
    random.Random(config["seed"] + epoch).shuffle(order)
    return order


def live(folder):
    c = read(folder / "config.json")
    file = folder / "progress.json"
    p = read(file)
    phase = p["phase"]
    epoch = min(c["epochs"], p["epoch"])
    order = fit_order(c, epoch)
    if phase == "fit":
        order = order[: p["next"]] or (fit_order(c, epoch - 1) if epoch > 1 else [])
    series = []
    with (FULL / (folder.name + ".log")).open() as stream:
        for line in stream:
            m = re.search(
                r" (fit|validation) epoch (\d+) rows (\d+) mean NLL ([\d.]+)", line
            )
            if not m:
                continue
            stage, num, rows, value = m.groups()
            if int(rows) > 0 and int(num) == epoch:
                series.append([stage, int(rows), float(value)])
    return {
        "id": folder.name,
        "base": REVIEWS.get(folder),
        "phase": phase,
        "epoch": epoch,
        "epochs": c["epochs"],
        "seen": p["seen"],
        "fit": c["fit_count"],
        "validation": c["validation_count"],
        "updated": file.stat().st_mtime,
        "nll": p["loss"] / p["seen"] if p["seen"] else None,
        "history": p["history"],
        "hours": c["train_seconds"][1] // 3600,
        "series": series,
        "minutes": order[-20:][::-1],
        "training_nll": p.get("training_nll") if phase == "validation" else None,
    }


@app.get("/api/live")
def training():
    return [
        live(FULL / key) for key in "ABC" if (FULL / key / "progress.json").exists()
    ]


@lru_cache(maxsize=2)
def packed(path):
    with np.load(
        io.BytesIO(zlib.decompress(path.read_bytes())), allow_pickle=False
    ) as raw:
        return dict(raw)


@lru_cache(maxsize=1)
def index(root):
    return {
        r[0] // 60: r
        for r in (
            list(map(int, line.split()))
            for line in (root / "minutes.txt").read_text().splitlines()
        )
    }


def identify(minute, ordinal):
    """Recover names from the original auth rows, keeping the cached topology."""
    source = read(FULL / "source.json")
    path = Path(source["auth"])
    stat = path.stat()
    if stat.st_size != source["bytes"] or stat.st_mtime_ns != source["mtime_ns"]:
        raise HTTPException(409, "Authentication source changed")
    idx = index(FULL)
    warm = max(0, minute - 5)
    while warm not in idx and warm > 0:
        warm -= 1
    _, offset, line, _ = idx[warm]
    prior = []
    with path.open("rb") as stream:
        stream.seek(offset)
        for num, raw in enumerate(stream, line + 1):
            t = int(raw.partition(b",")[0])
            if t >= minute * 60 + 300:
                break
            if b",LogOn," not in raw:
                continue
            _, _, _, a, b, _, _, action, _ = raw.rstrip().split(b",")
            if a == b or a in (b"", b"?") or b in (b"", b"?") or action != b"LogOn":
                continue
            if t >= minute * 60:
                if ordinal == 0:
                    break
                ordinal -= 1
            prior.append((t, a, b))
        else:
            raise HTTPException(409, "Event missing")
    if t >= minute * 60 + 300:
        raise HTTPException(409, "Event outside shard")
    pairs = {}
    for time, u, v in prior:
        if t - 300 <= time < t:
            pairs[u, v] = (pairs.get((u, v), (0, 0))[0] + 1, time)
    hosts = {a, b}
    for endpoint in (a, b):
        for incoming in (False, True):
            neighbors = [
                (-n, -last, u if incoming else v)
                for (u, v), (n, last) in pairs.items()
                if (v if incoming else u) == endpoint
            ]
            hosts.update(h for _, _, h in sorted(neighbors)[:4])
    return num, t, sorted(hosts), a, b, pairs


@app.get("/api/graph/{variant}")
def graph(
    variant: Literal["A", "B", "C"],
    minute: int = Query(ge=0),
    row: int | None = Query(None, ge=0),
):
    folder = FULL / variant
    c = read(folder / "config.json")
    p = read(folder / "progress.json")
    if (
        minute % 5
        or minute * 60 >= c["train_seconds"][1]
        or (
            p["epoch"] == 1
            and p["phase"] == "fit"
            and minute not in fit_order(c, 1)[: p["next"]]
        )
    ):
        raise HTTPException(404, "Choose a processed training shard")
    path = FULL / "cache" / f"{minute:05d}.z"
    if not path.is_file():
        raise HTTPException(404, "Shard unavailable")
    data = packed(path)
    meta = data["meta"]
    if not len(meta):
        raise HTTPException(404, "Empty shard")
    if row is None:
        row = int(np.argmin(abs(meta[:, 0].astype(int) - 8)))
    if row >= len(meta):
        raise HTTPException(404, "Row outside shard")
    n, e, s, d, y = map(int, meta[row])
    first, edge = map(int, meta[:row, :2].sum(axis=0))
    line, t, hosts, a, b, pairs = identify(minute, row)
    if len(hosts) != n or hosts[s] != a or hosts[d] != b:
        raise HTTPException(409, "Host mapping differs from cached graph")
    vocab = {v: k for k, v in c["vocabulary"].items()}
    nodes = []
    for i, host in enumerate(hosts):
        values = data["x"][first + i]
        nodes.append(
            {
                "id": i,
                "label": host.decode(),
                "features": [round(math.expm1(float(f))) for f in values],
                "tokens": [
                    vocab.get(int(token), "<UNK>")
                    for token in data["seq"][first + i]
                    if token
                ],
            }
        )
    edges = []
    for u, v in data["edges"][edge : edge + e].tolist():
        if (hosts[u], hosts[v]) not in pairs:
            raise HTTPException(409, "Edge missing from history")
        edges.append([u, v, pairs[hosts[u], hosts[v]][0]])
    return {
        "nodes": nodes,
        "edges": edges,
        "source": s,
        "destination": d,
        "category": vocab.get(y, "<UNK>"),
        "timestamp": t,
        "line": line,
        "row": row,
        "total": len(meta),
        "minute": minute,
        "batch": row // c["batch_size"] + 1,
    }


app.mount(
    "/",
    StaticFiles(directory=ROOT / "web/dist-monitor", html=True, check_dir=False),
    name="monitor",
)
