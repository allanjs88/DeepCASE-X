"""Simple Phase 3 example: load -> train -> fit interpreter -> validate -> save."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from deepcase_x.preprocessing.dataset import load_data
from deepcase_x.baselines.gnn_exp1.interpreter import Interpreter
from deepcase_x.baselines.gnn_exp1.model import DeepCASE

from ...paths import project_root
from ...device import cpu_state_dict

ROOT = project_root()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        type=Path,
        default=ROOT / "data/processed/lanl/graph_cache/graphs.pt",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "experiments/runs/baseline-new"
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--limit", type=int, help="Small subset for a smoke run only")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args(argv)
    if (
        args.batch_size < 1
        or args.epochs < 1
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error("epochs and limit must be positive")
    if args.output.exists():
        parser.error("Choose a new output directory")
    torch.set_num_threads(2)

    # 1. Training and two validation roles; later evaluation events are excluded.
    train, calibration, validation, labels, vocabulary = load_data(args.cache)
    if args.limit:
        train.graphs = train.graphs[: args.limit]
        calibration.graphs = calibration.graphs[: args.limit]
    print(
        f"Train: {len(train)}, calibration: {len(calibration)}, validation: {len(validation)}",
        flush=True,
    )

    # 2. Learn event categories; attack labels do not train the GRU/GNN.
    model = DeepCASE(len(vocabulary), device=args.device).fit(
        train, calibration, epochs=args.epochs, batch_size=args.batch_size
    )

    # 3. Store normal-period context references, then tune on development labels.
    interpreter = Interpreter().fit(model.network, train, batch_size=args.batch_size)
    scores = interpreter.score(model.network, validation, batch_size=args.batch_size)
    threshold = interpreter.calibrate(labels, scores)
    predictions = interpreter.predict(scores)

    # 4. These are tuning-set metrics, not independent test performance.
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    metrics = {
        "validation_precision": float(precision),
        "validation_recall": float(recall),
        "validation_f1": float(f1),
        "threshold": threshold,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "false_alert_rate": float(fp / (fp + tn)),
        "best_epoch": model.best_epoch,
        "smoke_run": args.limit is not None,
        "history": model.history,
        "device": str(model.device),
        "batch_size": args.batch_size,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    torch.save(
        {
            "state_dict": cpu_state_dict(model.network),
            "vocabulary": vocabulary,
            "config": {"context": 10, "hidden": 64, "layers": 2, "optimizer": "adam"},
        },
        args.output / "model.pt",
    )
    np.savez_compressed(
        args.output / "interpreter.npz",
        reference=interpreter.reference,
        categories=interpreter.categories,
        mean=interpreter.mean,
        scale=interpreter.scale,
        threshold=threshold,
        neighbors=5,
    )
    np.savez_compressed(
        args.output / "validation.npz",
        labels=labels,
        scores=scores,
        predictions=predictions,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
