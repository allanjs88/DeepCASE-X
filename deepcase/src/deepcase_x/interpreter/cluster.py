"""Cluster selected event contexts with frozen weights and export review artifacts."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ..artifacts import new_output, sha256, source_hashes, write_json
from ..context_builder.model import HybridContextBuilder
from ..evaluation.export_graphs import export_graphs
from ..paths import default_cache
from ..device import resolve_device
from ..preprocessing.dataset import GraphDataset
from .graph import GraphInterpreter


def cluster(
    cache_path,
    model_path,
    output,
    *,
    iterations=100,
    eps=0.1,
    min_samples=5,
    confidence=0.2,
    development_end=1072594,
    limit=None,
    batch_size=128,
    threads=2,
    device="auto",
):
    if (
        iterations < 0
        or not np.isfinite(eps)
        or eps <= 0
        or min(min_samples, batch_size, threads) < 1
        or not 0 <= confidence <= 1
    ):
        raise ValueError("Invalid clustering parameters")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    device = resolve_device(device)
    torch.set_num_threads(threads)
    cache_path, model_path = Path(cache_path).resolve(), Path(model_path).resolve()
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if cache["vocabulary"] != checkpoint["vocabulary"]:
        raise ValueError("Model/cache vocabulary mismatch")
    config = checkpoint["config"]
    model = HybridContextBuilder(
        len(checkpoint["vocabulary"]), config["hidden"], config["context"]
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    indices = [
        i
        for i, r in enumerate(cache["records"])
        if int(r["timestamp"]) <= development_end
    ][:limit]
    if not indices:
        raise ValueError("No events selected for clustering")
    records = [cache["records"][i] for i in indices]
    dataset = GraphDataset([cache["test"][i] for i in indices], config["context"])
    training = checkpoint.get("training")
    if training is None:
        # Existing experiment checkpoints keep training metadata beside the model.
        for name in ("training.json", "clusters.json"):
            path = model_path.parent / name
            if path.is_file():
                training = json.loads(path.read_text())
                break
    training = training or {}
    output = new_output(output)
    interpreter = GraphInterpreter(model, dataset, eps, min_samples, confidence)
    ids = torch.arange(len(dataset)).reshape(-1, 1)
    targets = torch.tensor([int(g.y.item()) for g in dataset]).reshape(-1, 1)
    with threadpool_limits(limits=threads):
        clusters = interpreter.cluster(
            ids, targets, iterations=iterations, batch_size=batch_size
        )
    fields = [
        "input_line",
        "timestamp",
        "source_user",
        "source_computer",
        "destination_computer",
        "event_category_id",
        "redteam_match_for_evaluation",
    ]
    with (output / "clusters.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields
            + ["cluster_id", "confidence", "context_tokens", "attention"],
        )
        writer.writeheader()
        for i, record in enumerate(records):
            writer.writerow(
                {
                    **{k: record[k] for k in fields},
                    "cluster_id": int(clusters[i]),
                    "confidence": float(interpreter.last_confidence[i]),
                    "context_tokens": json.dumps(interpreter.last_tokens[i].tolist()),
                    "attention": json.dumps(interpreter.last_attention[i].tolist()),
                }
            )
    groups = []
    for cluster_id in sorted(set(clusters.tolist())):
        members = np.flatnonzero(clusters == cluster_id)
        groups.append(
            {
                "id": int(cluster_id),
                "count": len(members),
                "redteam_matches": sum(
                    int(records[i]["redteam_match_for_evaluation"]) for i in members
                ),
                "categories": sorted(
                    {int(records[i]["event_category_id"]) for i in members}
                ),
            }
        )
    report = {
        "format_version": 1,
        "device": str(device),
        "architecture": "GRU + GraphSAGE + attention + original DBSCAN",
        "events": len(records),
        "best_epoch": checkpoint.get("best_epoch"),
        "history": training.get("history", []),
        "groups": groups,
        "eps": eps,
        "min_samples": min_samples,
        "confidence_threshold": confidence,
        "iterations": iterations,
        "development_end": development_end,
        "smoke_run": limit is not None or training.get("smoke_run", False),
        "source_cache": str(cache_path),
        "cache_sha256": sha256(cache_path),
        "model_sha256": sha256(model_path),
        "source_hashes": source_hashes(),
        "note": "Development clustering for analyst review. Red Team labels are display-only; clusters have not been assigned maliciousness scores. Cluster -1 combines noise and low-confidence events.",
    }
    # Retain the exact checkpoint so graph export is independent of the training directory.
    shutil.copy2(model_path, output / "model.pt")
    np.savez_compressed(
        output / "attention.npz",
        attention=interpreter.last_attention.numpy(),
        tokens=interpreter.last_tokens.numpy(),
        cluster_ids=clusters,
    )
    write_json(output / "clusters.json", report)
    export_graphs(output, cache_path)
    (output / "COMPLETE").touch()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=default_cache())
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--eps", type=float, default=0.1)
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--confidence", type=float, default=0.2)
    parser.add_argument("--development-end", type=int, default=1072594)
    parser.add_argument(
        "--limit", type=int, help="Limit review events for a marked smoke run"
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = vars(parser.parse_args(argv))
    cache_path, model_path = args.pop("cache"), args.pop("model")
    report = cluster(cache_path, model_path, **args)
    print(json.dumps({"events": report["events"], "smoke_run": report["smoke_run"]}))


if __name__ == "__main__":
    main()
