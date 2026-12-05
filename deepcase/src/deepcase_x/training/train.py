"""Train the hybrid context builder; clustering is a separate job."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.loader import DataLoader

from ..artifacts import new_output, sha256, source_hashes, write_json
from ..context_builder.model import HybridContextBuilder
from ..paths import default_cache
from ..device import resolve_device, cpu_state_dict
from ..preprocessing.dataset import GraphDataset


def nll(model, dataset, batch_size):
    model.eval()
    total = count = 0
    with torch.no_grad():
        for graph in DataLoader(dataset, batch_size=batch_size):
            graph = graph.to(next(model.parameters()).device)
            total += float(F.nll_loss(model(graph), graph.y, reduction="sum"))
            count += graph.y.numel()
    return total / count


def train(
    cache_path,
    output,
    *,
    epochs=10,
    limit=None,
    seed=7,
    batch_size=128,
    learning_rate=0.003,
    patience=3,
    threads=2,
    device="auto",
):
    if (
        min(epochs, batch_size, patience, threads) < 1
        or not np.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError(
            "Epochs, batch size, patience, threads, and learning rate must be positive"
        )
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    device = resolve_device(device)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    # Prepared PyG caches contain Python objects and must come from a trusted source.
    cache_path = Path(cache_path).resolve()
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    training = GraphDataset([g for _, _, g in cache["fit"]][:limit], 10)
    calibration = GraphDataset([g for _, _, g in cache["calibration"]][:limit], 10)
    if not len(training) or not len(calibration):
        raise ValueError("Training and calibration splits must both be nonempty")
    output = new_output(output)
    model = HybridContextBuilder(len(cache["vocabulary"])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loader = DataLoader(
        training,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    best, best_epoch, state, history = float("inf"), 0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = count = 0
        for graph in loader:
            graph = graph.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.nll_loss(model(graph), graph.y)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += float(loss.detach()) * len(graph.y)
            count += len(graph.y)
        validation = nll(model, calibration, batch_size)
        if not np.isfinite(validation):
            raise RuntimeError("Nonfinite calibration loss")
        history.append(
            {
                "epoch": epoch,
                "training_nll": total / count,
                "calibration_nll": validation,
            }
        )
        print(
            f"Epoch {epoch}: train={total / count:.5f}, calibration={validation:.5f}",
            flush=True,
        )
        if validation < best:
            best, best_epoch, state = (
                validation,
                epoch,
                cpu_state_dict(model),
            )
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(state)
    report = {
        "format_version": 1,
        "architecture": "GRU + GraphSAGE + attention",
        "best_epoch": best_epoch,
        "history": history,
        "smoke_run": limit is not None,
        "source_cache": str(cache_path),
        "cache_sha256": sha256(cache_path),
        "source_hashes": source_hashes(),
        "parameters": {
            "epochs": epochs,
            "limit": limit,
            "seed": seed,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "patience": patience,
            "threads": threads,
            "device": str(device),
        },
        "split_sizes": {"fit": len(training), "calibration": len(calibration)},
    }
    torch.save(
        {
            "state_dict": state,
            "vocabulary": cache["vocabulary"],
            "config": {"hidden": 64, "context": 10, "layers": 2},
            "best_epoch": best_epoch,
            "training": report,
        },
        output / "model.pt",
    )
    write_json(output / "training.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=default_cache())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit fit/calibration rows; marks model as a smoke run",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = vars(parser.parse_args(argv))
    cache_path = args.pop("cache")
    train(cache_path, **args)


if __name__ == "__main__":
    main()
