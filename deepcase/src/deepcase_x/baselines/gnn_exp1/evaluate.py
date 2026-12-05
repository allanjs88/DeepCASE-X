"""Build later-event graphs from raw logs and evaluate frozen model artifacts."""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from deepcase_x.baselines.gnn_exp1.context_builder import ContextBuilder
from deepcase_x.preprocessing.dataset import GraphDataset
from deepcase_x.preprocessing.graph_builder import RollingGraph
from deepcase_x.baselines.gnn_exp1.interpreter import novelty_scores, representations

from ...paths import project_root
from ...device import resolve_device
from ...preprocessing import graph_builder

EXPERIMENT = project_root()
PREPROCESSING = Path(graph_builder.__file__).parent
DATA = EXPERIMENT / "data/raw/lanl"
DEVELOPMENT_END = 1072594


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_graphs(auth, redteam_path, records, vocabulary, output):
    """Replay all eligible history in each target's causal 300-second window."""
    ranges = []
    for record in sorted(records, key=lambda r: int(r["timestamp"])):
        timestamp = int(record["timestamp"])
        left, right = max(0, timestamp - 300), timestamp
        if ranges and left <= ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], max(right, ranges[-1][1]))
        else:
            ranges.append((left, right))
    ranges_path = output / "ranges.txt"
    ranges_path.write_text("".join(f"{a} {b}\n" for a, b in ranges))
    executable = output / "filter"
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-std=c11",
            str(PREPROCESSING / "phase3_filter.c"),
            "-o",
            str(executable),
        ],
        check=True,
    )
    redteam = set()
    with redteam_path.open("rb") as stream:
        for line in stream:
            timestamp, user, source, destination = line.strip().split(b",")
            redteam.add((int(timestamp), user, source, destination))
    selected = {int(r["input_line"]): i for i, r in enumerate(records)}
    if len(selected) != len(records):
        raise ValueError("Duplicate target row IDs")
    graphs = [None] * len(records)
    labels = np.empty(len(records), dtype=np.int8)
    rolling = RollingGraph(max_length=20)
    pending, group_time, stats = [], None, None
    with subprocess.Popen(
        [str(executable), str(auth), str(ranges_path)],
        stdout=subprocess.PIPE,
        bufsize=1024 * 1024,
    ) as process:
        try:
            for raw in process.stdout:
                if raw.startswith(b"#stats\t"):
                    stats = dict(
                        zip(
                            [
                                "physical_rows",
                                "remote_logons",
                                "emitted_rows",
                                "malformed_rows",
                            ],
                            map(int, raw.strip().split(b"\t")[1:]),
                        )
                    )
                    continue
                line_id, raw = raw.split(b"\t", 1)
                row = raw.rstrip(b"\r\n").split(b",")
                timestamp = int(row[0])
                if timestamp != group_time:
                    if group_time is not None:
                        if timestamp - group_time > 300:
                            rolling.clear()
                        else:
                            for event in pending:
                                rolling.add(*event)
                    pending.clear()
                    rolling.expire(timestamp)
                    group_time = timestamp
                category = "|".join(
                    [r.decode("ascii") for r in row[5:9]] + [str(int(row[1] != row[2]))]
                )
                token = vocabulary.get(category, 1)
                position = selected.get(int(line_id))
                if position is not None:
                    record = records[position]
                    actual = (
                        timestamp,
                        row[1].decode(),
                        row[3].decode(),
                        row[4].decode(),
                        token,
                    )
                    expected = (
                        int(record["timestamp"]),
                        record["source_user"],
                        record["source_computer"],
                        record["destination_computer"],
                        int(record["event_category_id"]),
                    )
                    if actual != expected:
                        raise ValueError(f"Raw event mismatch at line {int(line_id)}")
                    label = int((timestamp, row[1], row[3], row[4]) in redteam)
                    if label != int(record["redteam_match_for_evaluation"]):
                        raise ValueError(f"Red Team mismatch at line {int(line_id)}")
                    graphs[position] = rolling.snapshot(
                        timestamp, row[3], row[4], token, position
                    )
                    labels[position] = label
                # The target and all same-timestamp events enter history only later.
                pending.append(
                    (timestamp, row[3], row[4], row[1], row[8].decode(), token)
                )
            if process.wait() != 0:
                raise RuntimeError("Raw-log filtering failed")
        except BaseException:
            process.terminate()
            raise
    if stats is None or any(graph is None for graph in graphs):
        raise ValueError("Incomplete raw-log extraction")
    return graphs, labels, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=EXPERIMENT / "experiments/runs/baseline-gnn-exp1",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=EXPERIMENT / "experiments/runs/baseline-evaluation-new",
    )
    parser.add_argument("--auth", type=Path, default=DATA / "auth.txt")
    parser.add_argument("--redteam", type=Path, default=DATA / "redteam.txt")
    parser.add_argument(
        "--events",
        type=Path,
        default=EXPERIMENT / "data/processed/lanl/predictions_matched.csv",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    torch.set_num_threads(2)
    output = args.output.resolve()
    if output.exists():
        parser.error("Output already exists; choose a fresh --output directory")
    checkpoint = torch.load(
        args.model_dir / "model.pt", map_location="cpu", weights_only=False
    )
    with np.load(args.model_dir / "interpreter.npz") as saved:
        reference = {key: saved[key] for key in saved.files}
    with args.events.open(newline="") as stream:
        # Only identity/category metadata and labels are retained, never old scores.
        fields = [
            "input_line",
            "timestamp",
            "source_user",
            "source_computer",
            "destination_computer",
            "event_category_id",
            "redteam_match_for_evaluation",
        ]
        records = [
            {key: row[key] for key in fields}
            for row in csv.DictReader(stream)
            if int(row["timestamp"]) > DEVELOPMENT_END
        ]
    records.sort(key=lambda r: int(r["input_line"]))
    if not records:
        raise ValueError("No later events selected")
    config = checkpoint["config"]
    network = ContextBuilder(
        len(checkpoint["vocabulary"]),
        hidden_size=config["hidden"],
        gnn_layers=config["layers"],
    )
    network.load_state_dict(checkpoint["state_dict"])
    network.to(resolve_device(args.device))
    network.eval()
    output.mkdir(parents=True, exist_ok=False)
    print(
        f"Rebuilding {len(records):,} later-event graphs from raw auth.txt; no training.",
        flush=True,
    )
    graphs, labels, scan = build_graphs(
        args.auth, args.redteam, records, checkpoint["vocabulary"], output
    )
    torch.save(
        {
            "graphs": graphs,
            "records": records,
            "labels": labels.tolist(),
            "vocabulary": checkpoint["vocabulary"],
        },
        output / "graphs.pt",
    )
    vectors, categories = representations(
        network, GraphDataset(graphs, config["context"]), 128
    )
    scores = novelty_scores(
        reference["reference"],
        reference["categories"],
        (vectors - reference["mean"]) / reference["scale"],
        categories,
        neighbors=int(reference["neighbors"]),
    )
    threshold = float(reference["threshold"])
    alerts = (scores > threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(labels, alerts, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, alerts, average="binary", zero_division=0
    )
    metrics = {
        "events": len(records),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_alert_rate": float(fp / (fp + tn)) if fp + tn else None,
        "threshold": threshold,
        "development_end": DEVELOPMENT_END,
        "model_sha256": digest(args.model_dir / "model.pt"),
        "interpreter_sha256": digest(args.model_dir / "interpreter.npz"),
        "event_list_sha256": digest(args.events),
        "redteam_sha256": digest(args.redteam),
        "evaluator_sha256": digest(__file__),
        "graph_builder_sha256": digest(PREPROCESSING / "graph_builder.py"),
        "auth_path": str(args.auth.resolve()),
        "auth_size": args.auth.stat().st_size,
        "auth_mtime_ns": args.auth.stat().st_mtime_ns,
        "scan": scan,
        "model_directory": str(args.model_dir.resolve()),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields + ["novelty_score", "alert", "outcome"]
        )
        writer.writeheader()
        for record, label, score, alert in zip(records, labels, scores, alerts):
            outcome = ("TP" if alert else "FN") if label else ("FP" if alert else "TN")
            writer.writerow(
                dict(
                    record,
                    novelty_score=float(score),
                    alert=int(alert),
                    outcome=outcome,
                )
            )
    report = f"""# Frozen-model evaluation on later LANL events

Model: `{args.model_dir.resolve()}`. No model fitting, reference fitting, or threshold tuning occurred.

| Metric | Value |
|---|---:|
| Events | {len(records):,} |
| Known attacks | {tp + fn:,} |
| Nonmatches | {tn + fp:,} |
| Precision | {precision:.2%} |
| Recall | {recall:.2%} |
| F1 | {f1:.2%} |
| False-alert rate | {metrics["false_alert_rate"]:.2%} |
| Frozen threshold | {threshold:.9f} |

| Actual label | No alert | Alert |
|---|---:|---:|
| Known attack | {fn} (FN) | {tp} (TP) |
| Nonmatch | {tn} (TN) | {fp} (FP) |

All target timestamps are greater than {DEVELOPMENT_END}. Graphs were rebuilt from raw
authentication history, using the preceding 300 seconds and excluding same-timestamp
events. Red Team records were matched to existing raw events, not inserted as features.
Labels were used only to verify labels and calculate evaluation metrics.

The selected later events are the historical Phase 3 evaluation sample. They were
excluded from this model's training and threshold tuning, but belong to the same
previously studied campaign: this is not a new independent campaign. Negatives are
sampled nonmatches, not verified benign activity; precision/F1 depend on this sample.

See [predictions.csv](predictions.csv) for every score, alert, label, and TP/FP/FN/TN
outcome. [metrics.json](metrics.json) records input hashes and scan provenance.
"""
    (output / "results.md").write_text(report)
    print(
        json.dumps(
            {
                k: metrics[k]
                for k in ["events", "tp", "fp", "fn", "tn", "precision", "recall", "f1"]
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
