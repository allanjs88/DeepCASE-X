"""EXP-3: learn from raw auth, cluster review contexts and match later events."""

import argparse
import json
import math
import sqlite3
import uuid
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import KDTree
from threadpoolctl import threadpool_limits

from .artifacts import new_output, sha256, write_json
from .auth_only import prepare
from .context_builder.model import HybridContextBuilder
from .device import resolve_device
from .interpreter.graph import GraphInterpreter
from .training.train import train


def query(model, pool, args, cluster):
    graphs = [item[2] for item in pool]
    adapter = GraphInterpreter(
        model, graphs, args.eps, args.min_samples, args.confidence
    )
    ids = torch.arange(len(graphs)).reshape(-1, 1)
    targets = torch.stack([g.y for g in graphs]).reshape(-1, 1)
    if cluster:
        labels = adapter.cluster(
            ids, targets, iterations=args.iterations, batch_size=args.batch_size
        )
    else:
        adapter.attended_context(
            ids,
            targets,
            threshold=args.confidence,
            iterations=args.iterations,
            batch_size=args.batch_size,
        )
        labels = np.full(len(pool), -1)
    # Keep row alignment even for low confidence and noise.
    vectors = adapter.vectorize(
        adapter.last_tokens, adapter.last_attention, model.features
    )
    return adapter, labels, vectors.toarray().round(4)


def match(review, future, eps):
    """Index unique review vectors by raw category. Abstain on overlapping clusters."""
    grouped = defaultdict(dict)
    for row in review:
        if row["cluster"] is not None:
            grouped[row["category"]][tuple(row["vector"])] = row["cluster"]
    trees = {
        key: (
            KDTree(np.array(list(points)), metric="manhattan"),
            np.array(list(points.values())),
        )
        for key, points in grouped.items()
    }
    for row in future:
        if row["status"] != "unmatched" or row["category"] not in trees:
            continue
        tree, ids = trees[row["category"]]
        indices = tree.query_radius([row["vector"]], r=eps)[0]
        candidates = set(ids[indices])
        if len(candidates) == 1:
            row.update(cluster=int(candidates.pop()), status="matched")
        elif candidates:
            row["status"] = "ambiguous"


def describe(pool, result, vocab, threshold, phase):
    adapter, labels, vectors = result
    names = {value: key for key, value in vocab.items()}
    rows = []
    for i, (_, record, graph) in enumerate(pool):
        confidence = float(adapter.last_confidence[i])
        if not math.isfinite(confidence):
            raise ValueError("Invalid optimized confidence")
        group = int(labels[i]) if labels[i] >= 0 else None
        if confidence < threshold or record["unseen"]:
            status = "unknown" if record["unseen"] else "low-confidence"
            group = None
        elif phase == "future":
            status = "unmatched"
        else:
            status = "clustered" if group is not None else "noise"
        context = [
            [names[int(t)], round(float(a), 5)]
            for t, a in zip(adapter.last_tokens[i], adapter.last_attention[i])
            if int(t)
        ]
        rows.append(
            {
                **record,
                "confidence": confidence,
                "cluster": group,
                "status": status,
                "phase": phase,
                "context": context,
                "pair": graph.target_attr[0].tolist(),
                "vector": vectors[i].tolist(),
            }
        )
    return rows


def save(out, report, review, future):
    with closing(sqlite3.connect(out / "review.sqlite")) as db, db:
        db.executescript("""
        CREATE TABLE run(id TEXT PRIMARY KEY, report TEXT, frozen TEXT);
        CREATE TABLE events(line INTEGER PRIMARY KEY, phase TEXT, status TEXT, cid INTEGER, data TEXT);
        CREATE INDEX by_group ON events(phase,cid,status);
        CREATE TABLE decisions(id INTEGER PRIMARY KEY, target TEXT, decision TEXT,
          reviewer TEXT, examples TEXT, note TEXT, created TEXT);
        """)
        db.executemany(
            "INSERT INTO events VALUES(?,?,?,?,?)",
            (
                (
                    r["input_line"],
                    r["phase"],
                    r["status"],
                    r["cluster"],
                    json.dumps(r, allow_nan=False),
                )
                for pool in (review, future)
                for r in pool
            ),
        )
        db.execute(
            "INSERT INTO run VALUES(?,?,NULL)", (report["run_id"], json.dumps(report))
        )
    write_json(out / "report.json", report)


def main(argv=None, *, complete_review=False, full_window=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, nargs=4, default=[1800, 300, 300, 1200])
    if full_window:
        parser.add_argument("--start", type=int, default=150600)
        parser.set_defaults(seconds=[360, 60, 180, 480], limit=None)
    else:
        parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--eps", type=float, default=0.1)
    parser.add_argument("--confidence", type=float, default=0.2)
    parser.add_argument("--min-samples", type=int, default=5)
    if complete_review:
        parser.set_defaults(seconds=[1800, 300, 60, 60])
    args = parser.parse_args(argv)
    if (
        min(
            *args.seconds,
            1 if full_window else args.limit,
            args.epochs,
            args.batch_size,
            args.iterations,
            args.min_samples,
        )
        < 1
        or not 0 < args.eps < float("inf")
        or not 0 <= args.confidence <= 1
    ):
        parser.error("Invalid experiment parameters")
    device = resolve_device("cuda")
    torch.ones(1, device=device).item()
    out = new_output(args.output)
    print("Building fresh graphs from", args.auth.resolve(), flush=True)
    pools, vocab, counts, start = prepare(
        args.auth,
        args.seconds,
        args.limit,
        args.seed,
        complete_review=complete_review,
        start_at=getattr(args, "start", None),
    )
    fit, validation, review_pool, future_pool = pools
    cache = out / "training_graphs.pt"
    torch.save({"fit": fit, "calibration": validation, "vocabulary": vocab}, cache)
    training = train(
        cache,
        out / "training",
        epochs=args.epochs,
        seed=args.seed,
        batch_size=args.batch_size,
        device="cuda",
    )
    path = out / "training/model.pt"
    model = HybridContextBuilder(len(vocab))
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    )
    model.to(device).eval()
    with threadpool_limits(limits=2):
        print("Clustering review sequences", flush=True)
        review = describe(
            review_pool,
            query(model, review_pool, args, True),
            vocab,
            args.confidence,
            "review",
        )
        print("Matching held-out sequences without updating clusters", flush=True)
        future = describe(
            future_pool,
            query(model, future_pool, args, False),
            vocab,
            args.confidence,
            "future",
        )
        match(review, future, args.eps)
    name = "EXP-3-Semi-Supervised-GNN"
    if complete_review:
        name = "EXP-4-Auth-Only-Continuous"
    if full_window:
        name = "EXP-5-Auth-Only-Full-Window"
    report = {
        "experiment": name,
        "run_id": uuid.uuid4().hex,
        "run": out.name,
        "start": start,
        "eligible": counts,
        "sampled": list(map(len, pools)),
        "parameters": {
            k: str(v.resolve()) if isinstance(v, Path) else v
            for k, v in vars(args).items()
        },
        "graph_sha256": training["cache_sha256"],
        "model_sha256": sha256(path),
        "device": training["parameters"]["device"],
        "best_epoch": training["best_epoch"],
        "review": dict(Counter(r["status"] for r in review)),
        "clusters": len({r["cluster"] for r in review if r["cluster"] is not None}),
    }
    save(out, report, review, future)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
