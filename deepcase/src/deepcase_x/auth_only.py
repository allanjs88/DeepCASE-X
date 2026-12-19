"""Train, calibrate and group unusual remote LogOns from raw LANL auth alone."""

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from torch.nn import functional as F
from torch_geometric.loader import DataLoader

from .artifacts import new_output, write_json
from .context_builder.model import HybridContextBuilder
from .preprocessing.graph_builder import RollingGraph
from .training.train import train


def prepare(auth, seconds, limit, seed, *, complete_review=False, start_at=None):
    """Sample targets uniformly per period, keeping all eligible history."""
    vocab = {"<PAD>": 0, "<UNK>": 1}
    history = RollingGraph()
    samples = [[] for _ in seconds]
    counts = [0] * len(seconds)
    rng = random.Random(seed)
    pending = []
    start = previous = None
    boundaries = np.cumsum(seconds).tolist()
    period = 0
    with Path(auth).open(newline="") as stream:
        for line, row in enumerate(csv.reader(stream), 1):
            if len(row) != 9:
                raise ValueError(f"Expected nine raw auth fields at line {line}")
            t = int(row[0])
            if start_at is not None and t < start_at:
                continue
            if start is None:
                start = t if start_at is None else start_at
            if previous is not None and t < previous:
                raise ValueError(f"Out of order at line {line}")
            while t - start >= boundaries[period]:
                period += 1
                if period == len(seconds):
                    break
            if period == len(seconds):
                break
            if previous != t:
                for event in pending:
                    history.add(*event)
                pending.clear()
                history.expire(t)
                previous = t
            _, user, other, src, dst, method, kind, action, result = row
            if action != "LogOn" or src == dst or {src, dst} & {"", "?"}:
                continue
            category = "|".join([method, kind, action, result, str(int(user != other))])
            if period == 0:
                vocab.setdefault(category, len(vocab))
            token = vocab.get(category, 1)
            pending.append((t, src, dst, user, result, token))
            pool = samples[period]
            counts[period] += 1
            cap = limit if not complete_review or period < 2 else None
            slot = (
                len(pool)
                if cap is None or len(pool) < cap
                else rng.randrange(counts[period])
            )
            if cap is None or slot < cap:
                record = {
                    "input_line": line,
                    "timestamp": t,
                    "user": user,
                    "source": src,
                    "destination": dst,
                    "category": category,
                    "unseen": token == 1,
                }
                item = (line, record, history.snapshot(t, src, dst, token, 0))
                if slot == len(pool):
                    pool.append(item)
                else:
                    pool[slot] = item
    if not all(counts):
        raise ValueError(f"Need four nonempty periods. Eligible counts were {counts}")
    for pool in samples:
        pool.sort(key=lambda item: item[0])
    return samples, vocab, counts, start


@torch.no_grad()
def score(model, pool):
    """Score before any target-conditioned attention optimization."""
    losses, vectors = [], []
    for batch in DataLoader([item[2] for item in pool], batch_size=128):
        _, one_hot, attention = model.attention_inputs(batch)
        logp = model.decoder_event(one_hot, attention)
        losses.append(F.nll_loss(logp, batch.y, reduction="none"))
        context = (one_hot * attention.unsqueeze(-1)).sum(1)
        context[:, 0] = 0  # Ignore padding in the similarity calculation.
        vectors.append(
            torch.cat(
                [
                    F.one_hot(batch.y, model.features),
                    F.normalize(context),
                    batch.target_attr,
                ],
                dim=1,
            )
        )
    return torch.cat(losses).numpy(), torch.cat(vectors).numpy()


def review(pool, losses, vectors, threshold, eps, minimum, output):
    flagged = np.flatnonzero(losses > threshold)
    labels = np.full(len(pool), -2)
    if len(flagged):
        labels[flagged] = DBSCAN(eps=eps, min_samples=minimum).fit_predict(
            vectors[flagged]
        )
    grouped = labels >= 0
    sizes = Counter(labels[grouped].tolist())
    silhouette = None
    if 1 < len(sizes) < grouped.sum():
        silhouette = float(silhouette_score(vectors[grouped], labels[grouped]))
    with (output / "events.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, [*pool[0][1], "nll", "flagged", "cluster"])
        writer.writeheader()
        for i in np.argsort(-losses):
            writer.writerow(
                dict(
                    pool[i][1],
                    nll=losses[i],
                    flagged=labels[i] != -2,
                    cluster=labels[i] if labels[i] != -2 else "",
                )
            )
    return {
        "threshold": threshold,
        "evaluated": len(pool),
        "flagged": len(flagged),
        "flag_rate": len(flagged) / len(pool),
        "mean_nll": float(losses.mean()),
        "unseen": sum(item[1]["unseen"] for item in pool),
        "cluster_sizes": dict(sizes),
        "noise": int((labels == -1).sum()),
        "silhouette": silhouette,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", nargs=4, type=int, default=[1800, 300, 300, 1200])
    parser.add_argument(
        "--limit", type=int, default=5000, help="Maximum targets per period"
    )
    parser.add_argument("--quantile", type=float, default=0.99)
    parser.add_argument("--eps", type=float, default=0.5)
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=["cpu", "auto", "cuda"], default="cuda")
    args = parser.parse_args(argv)
    if (
        min(*args.seconds, args.limit, args.epochs, args.min_samples) < 1
        or not 0 < args.quantile < 1
        or not 0 < args.eps < float("inf")
    ):
        parser.error("Require positive sizes and eps, and 0 < quantile < 1")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error(
                "CUDA required for training. Check the NVIDIA driver and PyTorch."
            )
        torch.ones(1, device="cuda").item()
        print("Training GPU", torch.cuda.get_device_name(0), flush=True)
    out = new_output(args.output)
    print("Building fresh graphs from", args.auth.resolve(), flush=True)
    pools, vocab, counts, start = prepare(
        args.auth, args.seconds, args.limit, args.seed
    )
    fit, validation, calibration, test = pools
    # The existing trainer calls its early-stopping set "calibration".
    cache = out / "training_graphs.pt"
    torch.save({"fit": fit, "calibration": validation, "vocabulary": vocab}, cache)
    training = train(
        cache, out / "training", epochs=args.epochs, seed=args.seed, device=args.device
    )
    write_json(
        out / "provenance.json",
        {
            "raw_auth": str(args.auth.resolve()),
            "graph_cache": training["source_cache"],
            "graph_sha256": training["cache_sha256"],
            "training_device": training["parameters"]["device"],
            "vocabulary_source": "fit period only",
        },
    )
    model = HybridContextBuilder(len(vocab))
    checkpoint = torch.load(
        out / "training/model.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    reference, _ = score(model, calibration)
    threshold = float(np.quantile(reference, args.quantile, method="higher"))
    metrics = review(
        test, *score(model, test), threshold, args.eps, args.min_samples, out
    )
    metrics.update(
        start=start,
        eligible=counts,
        sampled=list(map(len, pools)),
        calibration_rate=float((reference > threshold).mean()),
        parameters={
            k: str(v.resolve()) if isinstance(v, Path) else v
            for k, v in vars(args).items()
        },
    )
    write_json(out / "report.json", metrics)
    print((out / "report.json").read_text())


if __name__ == "__main__":
    main()
