"""EXP-6 full coverage training. Restart with the same arguments to resume."""

import argparse
import fcntl
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .artifacts import sha256, write_json
from .context_builder.model import HybridContextBuilder
from .device import resolve_device
from .exp6_data import (
    ENDS,
    VALID,
    WIDTH,
    Shards,
    batches,
    index_auth,
    unpack,
    vocabulary,
)


def atomic_save(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def run(args):
    root = args.output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    out = root / args.variant
    out.mkdir(exist_ok=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    device = resolve_device("cuda")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    end = ENDS[args.variant]
    with (root / "index.lock").open("a") as index_lock:
        fcntl.flock(index_lock, fcntl.LOCK_EX)
        index, categories = index_auth(args.auth, root)
        identity = {
            "auth": str(args.auth.resolve()),
            "bytes": args.auth.stat().st_size,
            "mtime_ns": args.auth.stat().st_mtime_ns,
            "index_sha256": sha256(root / "minutes.txt"),
            "categories_sha256": sha256(root / "categories.txt"),
        }
        source = root / "source.json"
        if source.exists() and json.loads(source.read_text()) != identity:
            raise ValueError("Auth or index changed; choose a new directory")
        write_json(source, identity)
    vocab = vocabulary(categories, end)
    params = {
        "variant": args.variant,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_seconds": [0, end * 60],
        "validation_seconds": [v * 60 for v in VALID],
        "fit_count": index[end][3] - index[0][3],
        "validation_count": index[VALID[1]][3] - index[VALID[0]][3],
        "vocabulary": vocab,
        "input": identity,
    }
    manifest = out / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != params:
        raise ValueError("Configuration changed; choose a fresh output")
    write_json(manifest, params)
    print(
        "EXP-6" + args.variant,
        params["fit_count"],
        "training examples per epoch",
        flush=True,
    )
    model = HybridContextBuilder(len(vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    path = out / "resume.pt"
    progress = {
        "epoch": 1,
        "phase": "fit",
        "next": 0,
        "seen": 0,
        "loss": 0.0,
        "history": [],
    }
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.cuda.set_rng_state(saved["rng"])
        progress = saved["progress"]
    shards = Shards(args.auth, root, index, categories)

    def checkpoint():
        atomic_save(
            {
                "progress": progress,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng": torch.cuda.get_rng_state(),
            },
            path,
        )
        write_json(out / "progress.json", progress)
        print(
            time.strftime("%F %T"),
            progress["phase"],
            "epoch",
            progress["epoch"],
            "rows",
            progress["seen"],
            "mean NLL",
            round(progress["loss"] / max(1, progress["seen"]), 6),
            flush=True,
        )

    while progress["epoch"] <= args.epochs:
        epoch = progress["epoch"]
        fit = progress["phase"] == "fit"
        model.train(fit)
        order = list(range(0, end, WIDTH) if fit else range(*VALID, WIDTH))
        if fit:
            random.Random(args.seed + epoch).shuffle(order)
        first = progress["next"]
        if first < len(order):
            loader = DataLoader(
                shards,
                sampler=order[first:],
                batch_size=None,
                num_workers=args.workers,
                multiprocessing_context="spawn" if args.workers else None,
            )
            for j, filename in enumerate(loader, first):
                total = torch.zeros((), device=device)
                for graph in batches(unpack(filename), len(vocab), args.batch_size):
                    graph = graph.to(device)
                    with torch.set_grad_enabled(fit):
                        loss = F.nll_loss(model(graph), graph.y)
                        if not torch.isfinite(loss):
                            raise RuntimeError(f"Nonfinite loss at {filename}")
                        if fit:
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                            optimizer.step()
                    progress["seen"] += len(graph.y)
                    total += loss.detach() * len(graph.y)
                progress["next"] = j + 1
                progress["loss"] += float(total)
                if j == first or (j + 1) % 10 == 0 or j + 1 == len(order):
                    checkpoint()
        if progress["seen"] != params[progress["phase"] + "_count"]:
            raise ValueError("Epoch coverage mismatch")
        nll = progress["loss"] / progress["seen"]
        if fit:
            progress.update(training_nll=nll, phase="validation")
        else:
            row = {
                "epoch": epoch,
                "training_nll": progress["training_nll"],
                "validation_nll": nll,
            }
            if not progress["history"] or nll < min(
                r["validation_nll"] for r in progress["history"]
            ):
                atomic_save(
                    {
                        "state_dict": model.state_dict(),
                        "vocabulary": vocab,
                        "best_epoch": epoch,
                        "config": {"hidden": 64, "context": 10, "layers": 2},
                    },
                    out / "model.pt",
                )
            progress["history"].append(row)
            write_json(
                out / "training.json",
                {
                    "history": progress["history"],
                    "best_epoch": min(
                        progress["history"], key=lambda r: r["validation_nll"]
                    )["epoch"],
                },
            )
            progress.update(
                epoch=epoch + 1, phase="fit" if epoch < args.epochs else "complete"
            )
        progress.update(next=0, seen=0, loss=0.0)
        checkpoint()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--auth", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--variant", choices=list(ENDS), required=True)
    cli.add_argument("--epochs", type=int, default=10)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--batch-size", type=int, default=1024)
    cli.add_argument("--seed", type=int, default=7)
    args = cli.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0:
        cli.error("Invalid sizes")
    run(args)
