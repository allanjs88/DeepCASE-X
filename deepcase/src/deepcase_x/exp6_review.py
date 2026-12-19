"""Generate a separate one-minute analyst preview per completed EXP-6 model."""

import json
import uuid
from argparse import Namespace
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from .context_builder.model import HybridContextBuilder
from .exp3 import describe, match, query, save, sha256
from .preprocessing.graph_builder import RollingGraph


def window(auth, index, start, vocab):
    minute = start // 60
    _, offset, before, _ = index[minute - 5]
    graph = RollingGraph()
    pending = []
    pool = []
    previous = None
    with auth.open("rb") as stream:
        stream.seek(offset)
        for line, raw in enumerate(stream, before + 1):
            stamp, user, other, src, dst, method, kind, action, result = (
                raw.decode().rstrip().split(",")
            )
            t = int(stamp)
            if t >= start + 60:
                break
            if action != "LogOn" or src == dst or {src, dst} & {"", "?"}:
                continue
            if t != previous:
                for event in pending:
                    graph.add(*event)
                pending.clear()
                graph.expire(t)
                previous = t
            category = "|".join([method, kind, action, result, str(int(user != other))])
            token = vocab.get(category, 1)
            pending.append((t, src, dst, user, result, token))
            if t >= start:
                record = {
                    "input_line": line,
                    "timestamp": t,
                    "user": user,
                    "source": src,
                    "destination": dst,
                    "category": category,
                    "unseen": token == 1,
                }
                pool.append((line, record, graph.snapshot(t, src, dst, token, 0)))
    if len(pool) != index[minute + 1][3] - index[minute][3]:
        raise ValueError("Unexpected event count")
    return pool


def main():
    root = Path("data/processed/exp6-full-20261217")
    source = json.loads((root / "source.json").read_text())
    auth = Path(source["auth"])
    if (
        auth.stat().st_size != source["bytes"]
        or auth.stat().st_mtime_ns != source["mtime_ns"]
        or sha256(root / "minutes.txt") != source["index_sha256"]
    ):
        raise ValueError("Changed input")
    index = {
        r[0] // 60: r
        for r in (
            list(map(int, line.split()))
            for line in (root / "minutes.txt").read_text().splitlines()
        )
    }
    args = Namespace(
        eps=0.1, min_samples=5, confidence=0.2, iterations=100, batch_size=128
    )
    for variant in "ABC":
        folder = root / variant
        if json.loads((folder / "progress.json").read_text())["phase"] != "complete":
            continue
        path = folder / "model.pt"
        out = root / "preview" / variant
        if (out / "report.json").exists():
            continue
        print("Preparing", variant)
        config = json.loads((folder / "config.json").read_text())
        torch.manual_seed(config["seed"])
        ck = torch.load(path, map_location="cpu", weights_only=True)
        vocab = ck["vocabulary"]
        model = HybridContextBuilder(len(vocab))
        model.load_state_dict(ck["state_dict"])
        model.to("cuda").eval()
        rows = []
        for phase, start in [("review", 3024000), ("future", 3888000)]:
            pool = window(auth, index, start, vocab)
            print(phase, len(pool))
            rows.append(
                describe(
                    pool,
                    query(model, pool, args, phase == "review"),
                    vocab,
                    args.confidence,
                    phase,
                )
            )
        review, future = rows
        match(review, future, args.eps)
        report = {
            "run_id": uuid.uuid4().hex,
            "experiment": "EXP-6" + variant,
            "run": "Day 36 preview",
            "device": "cuda",
            "best_epoch": ck["best_epoch"],
            "model_sha256": sha256(path),
            "sampled": [
                config["fit_count"],
                config["validation_count"],
                len(review),
                len(future),
            ],
            "review_seconds": [3024000, 3024060],
            "future_seconds": [3888000, 3888060],
            "parameters": vars(args),
        }
        out.mkdir(parents=True)
        save(out, report, review, future)
        print("Saved", variant)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
