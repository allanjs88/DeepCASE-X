"""Create a Markdown report and Matplotlib figure from saved metrics; no training."""

import argparse
import json
from pathlib import Path

from ...paths import project_root

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        default=project_root() / "experiments/runs/baseline-gnn-exp1",
    )
    args = parser.parse_args(argv)
    metrics = json.loads((args.run / "metrics.json").read_text())
    history = metrics["history"]
    epochs = [row["epoch"] for row in history]
    best = next(row for row in history if row["epoch"] == metrics["best_epoch"])
    tp, fp, fn, tn = (metrics[key] for key in ("tp", "fp", "fn", "tn"))

    plt.rcParams.update(
        {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, (loss_ax, matrix_ax) = plt.subplots(
        1,
        2,
        figsize=(13, 5.2),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.5, 1]},
    )
    fig.suptitle(
        "DeepCASE Phase 3 — training and development validation"
        + (" (SMOKE TEST)" if metrics.get("smoke_run") else ""),
        fontsize=16,
    )
    loss_ax.plot(
        epochs,
        [r["training_nll"] for r in history],
        "o-",
        color="#2563eb",
        label="Training NLL",
    )
    loss_ax.plot(
        epochs,
        [r["validation_nll"] for r in history],
        "s-",
        color="#d97706",
        label="Calibration NLL",
    )
    loss_ax.axvline(best["epoch"], color="#64748b", linestyle="--", linewidth=1)
    loss_ax.scatter(
        [best["epoch"]],
        [best["validation_nll"]],
        s=130,
        facecolors="none",
        edgecolors="#111827",
        zorder=5,
    )
    loss_ax.annotate(
        f"Selected epoch {best['epoch']}\nNLL = {best['validation_nll']:.4f}",
        xy=(best["epoch"], best["validation_nll"]),
        xytext=(0.04, 0.80),
        textcoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": "#475569"},
    )
    loss_ax.set(
        title="Event-category prediction loss (lower is better)",
        xlabel="Epoch",
        ylabel="Mean negative log-likelihood",
    )
    loss_ax.set_xticks(epochs)
    loss_ax.grid(alpha=0.2)
    loss_ax.legend(loc="upper right")

    matrix = [[tn, fp], [fn, tp]]
    matrix_ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(tn, fp, fn, tp))
    for row in range(2):
        for col in range(2):
            count = matrix[row][col]
            matrix_ax.text(
                col,
                row,
                f"{count:,}",
                ha="center",
                va="center",
                fontsize=20,
                color="white" if count > max(tn, fp, fn, tp) / 2 else "#172554",
            )
    matrix_ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["No alert", "Alert"],
        yticklabels=["Nonmatch", "Known attack"],
        xlabel="Model decision",
        ylabel="Recorded label",
        title=f"Development decisions ({tp + fp + fn + tn:,} events)",
    )
    matrix_ax.text(
        0.5,
        -0.28,
        f"Precision {metrics['validation_precision']:.2%}  |  Recall {metrics['validation_recall']:.2%}\n"
        f"F1 {metrics['validation_f1']:.2%}  |  False-alert rate {metrics['false_alert_rate']:.2%}",
        transform=matrix_ax.transAxes,
        ha="center",
        fontsize=10,
    )
    fig.savefig(args.run / "results.png", dpi=180)
    fig.savefig(args.run / "results.svg")
    plt.close(fig)

    report = f"""# Phase 3 experiment: {args.run.name}

Source: [metrics.json](metrics.json). This report reads saved results; it does not retrain the model.

The run completed **{len(history)} epochs** and selected **epoch {best["epoch"]}**.
Its development F1 was **{metrics["validation_f1"]:.2%}**.

![Training loss and development confusion matrix](results.png)

[Vector figure (SVG)](results.svg)

## Attack-alert results

| Metric | Value |
|---|---:|
| Development events | {tp + fp + fn + tn:,} |
| Known attack events | {tp + fn:,} |
| Nonmatching events | {tn + fp:,} |
| Precision: TP / (TP + FP) | {metrics["validation_precision"]:.2%} |
| Recall: TP / (TP + FN) | {metrics["validation_recall"]:.2%} |
| F1: 2TP / (2TP + FP + FN) | {metrics["validation_f1"]:.2%} |
| False-alert rate: FP / (FP + TN) | {metrics["false_alert_rate"]:.2%} |
| Novelty threshold (alert when score > threshold) | {metrics["threshold"]:.9f} |

| Recorded label | No alert | Alert |
|---|---:|---:|
| Nonmatch | {tn:,} (TN) | {fp:,} (FP) |
| Known attack | {fn:,} (FN) | {tp:,} (TP) |

Precision describes how many alerts match known attacks; recall describes how many
known attacks were detected. Nonmatches have no matching Red Team label and are
not necessarily verified benign events.

## Understanding the training history

Each epoch is one pass through the 45,000 training graphs. `training_nll` is
the mean event-category prediction loss during training. `validation_nll` is
the loss on the separate 5,000 pre-attack calibration graphs. **Lower is better;
these numbers are not accuracy percentages or attack-detection F1.**

The best calibration loss was **{best["validation_nll"]:.6f}** at epoch
**{best["epoch"]}**. The model restores this epoch's weights. With patience 3,
training stops after three consecutive epochs without a new lowest calibration
loss; an epoch limit is a maximum, not a required number of epochs.

| Epoch | Training NLL | Calibration NLL (`validation_nll`) | Selected |
|---|---:|---:|---|
"""
    for row in history:
        selected = "Yes" if row["epoch"] == best["epoch"] else ""
        report += f"| {row['epoch']} | {row['training_nll']:.6f} | {row['validation_nll']:.6f} | {selected} |\n"
    report += (
        """
## Interpretation

This experiment uses context 10, a 64-unit GRU, two GraphSAGE layers, Adam at
0.003, and a category-conditioned fifth-neighbor novelty interpreter.
Development labels select the alert threshold under a 5% nonmatch alert-rate
cap. The final alert metrics are measured on those same 2,163 development
events, so they are **threshold-tuning results, not independent test results**.
The 5,000 calibration graphs used for epoch selection are a different set.

For this epochs30 run, epoch 10 was best and epochs 11–13 did not improve
calibration loss. Restoring epoch 10 reproduced the original Phase 3 winner's
development results: 335 detected attacks, 31 false alerts, and 17 missed attacks.
The additional epochs did not improve these results. Later-event evaluation
is not included in this report.
"""
        if args.run.name == "epochs30"
        and best["epoch"] == 10
        and (tp, fp, fn) == (335, 31, 17)
        else "\nMetrics are measured on the development data used to tune the threshold, not an independent test.\n"
    )
    (args.run / "results.md").write_text(report)
    print(f"Created {args.run / 'results.md'}, results.png, and results.svg")


if __name__ == "__main__":
    main()
