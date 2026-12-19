**auth-only anomaly detection and clustering pipeline** in `DeepCASE-X` 
The existing labeled experiment remains unchanged. The new pipeline requires neither `redteam.txt` nor attack labels.

## 1. Experimental results

I completed a 10-epoch CPU experiment using `auth_150000_154000.txt`.

| Metric | Result |
|---|---:|
| Training events | 5,000 |
| Validation events | 5,000 |
| Calibration events | 5,000 |
| Evaluation events | 5,000 |
| Suspicious events | **49** |
| Suspicious event rate | 0.98% |
| Clusters discovered | **3** |
| Clustered suspicious events | 33 |
| Isolated suspicious events | 16 |
| Silhouette score | 0.7975 |

### Cluster distribution

| Cluster | Events | Interpretation |
|---|---:|---|
| 0 | 7 | Similar anomalous contexts |
| 1 | 17 | Largest anomalous group |
| 2 | 9 | Similar anomalous contexts |
| -1 | 16 | Isolated anomalies requiring individual review |

Interestingly, all three clusters contain successful NTLM network logons. The model distinguishes them through their historical contexts and graph features.

**These results demonstrate anomaly detection and grouping capability. They do not establish that the detected events are attacks.**

You can inspect the actual results here.

- [Suspicious events and cluster assignments](./DeepCASE-X/data/processed/auth-review-150000/events.csv)
- [Experiment metrics](./DeepCASE-X/data/processed/auth-review-150000/report.json)

## 2. Updated architecture

```mermaid
flowchart TD
    A[Raw auth.txt] --> B[Preprocessing]
    B --> C[Temporal host graphs]
    C --> D[GRU + GraphSAGE]
    D --> E[Attention encoder-decoder]
    E --> F[Event prediction probability]
    F --> G[Anomaly score]
    G --> H{Above calibrated threshold?}
    H -->|No| I[Unflagged event]
    H -->|Yes| J[Suspicious event]
    J --> K[DBSCAN interpreter]
    K --> L[Similar event clusters]
    K --> M[Isolated anomalies]
```

### Stage 1 — Preprocessing

The pipeline reads raw authentication records and retains remote `LogOn` events.

It creates four chronological partitions to prevent future information from influencing training.

| Partition | Purpose |
|---|---|
| Training | Learn authentication behavior |
| Validation | Select the best training epoch |
| Calibration | Establish the anomaly threshold |
| Evaluation | Detect previously unseen suspicious behavior |

The vocabulary is learned exclusively from the training period.

### Stage 2 — Context builder

Each authentication event receives a causal graph containing information from the preceding 300 seconds.

The graph includes:

- Source and destination computers.
- Previous authentication sequences.
- Neighboring computers.
- Historical authentication counts.
- Failed authentication ratios.
- Previous source-destination interactions.

Events occurring at the same timestamp cannot influence one another.

### Stage 3 — GRU + GNN + encoder-decoder

The existing hybrid neural architecture is reused.

The model learns to predict an authentication event given its preceding context. This is **self-supervised learning**, since the authentication event itself provides the training target.

The anomaly score is calculated using negative log-likelihood.

\[
S(e_t)=-\log P(e_t\mid C_t,G_t)
\]

Where:

- \(e_t\) is the observed authentication event.
- \(C_t\) is its historical sequence.
- \(G_t\) is its historical graph.

| Predicted probability | Anomaly score |
|---:|---:|
| 0.99 | 0.010 |
| 0.80 | 0.223 |
| 0.10 | 2.303 |
| 0.01 | 4.605 |
| 0.001 | 6.908 |

Higher scores indicate more unexpected behavior.

The experiment automatically calculated an anomaly threshold of **2.75685** using the calibration period's 99th percentile.

### Stage 4 — Interpreter

The new auth-only interpreter applies DBSCAN to suspicious events using:

- Observed event category.
- Attention-weighted historical context.
- Historical source-destination graph features.

DBSCAN discovers groups without requiring a predefined number of clusters.

An event assigned to cluster `-1` remains suspicious and should be reviewed individually.

## 3. Code changes

| File | Purpose |
|---|---|
| [auth_only.py](./DeepCASE-X/deepcase/src/deepcase_x/auth_only.py) | New end-to-end auth-only pipeline |
| [test_auth_only.py](./DeepCASE-X/tests/test_auth_only.py) | Tests for temporal isolation, vocabulary, thresholds and clustering |
| [auth-only.md](./DeepCASE-X/docs/auth-only.md) | Execution and interpretation guide |
| [README.md](./DeepCASE-X/README.md) | Link to the new experiment |

The implementation reuses your existing `RollingGraph`, `HybridContextBuilder` and training functions.

All three tests executed successfully, and the new code passes Ruff checks.

## 4. Commands to run locally

### Step 1 — Activate your environment

```bash
cd /home/allanmurillo/Documents/src/deepcase/DeepCASE-GNN/DeepCASE-X

source .venv/bin/activate

export PYTHONPATH="$PWD/deepcase/src"
```

### Step 2 — Define the dataset directory

```bash
LANL="../DeepCASE/example/data/lanl"
```

### Step 3 — Reproduce my experiment

```bash
RUN="data/processed/auth-review-$(date +%Y%m%d-%H%M%S)"
```

```bash
python -u -m deepcase_x.auth_only \
  --auth "$LANL/auth_150000_154000.txt" \
  --output "$RUN" \
  --seconds 1800 300 300 1200 \
  --limit 5000 \
  --epochs 10 \
  --quantile 0.99 \
  --eps 0.5 \
  --min-samples 5 \
  --seed 7 \
  --device cpu
```

This single command executes all four pipeline stages.

### Parameter explanation

| Parameter | Meaning |
|---|---|
| `--seconds 1800 300 300 1200` | Duration of each chronological partition |
| `--limit 5000` | Maximum sampled targets per partition |
| `--epochs 10` | Maximum training epochs |
| `--quantile 0.99` | Anomaly threshold percentile |
| `--eps 0.5` | DBSCAN neighborhood distance |
| `--min-samples 5` | Minimum neighborhood density |
| `--seed 7` | Reproducibility |
| `--device cpu` | Training device |

### Step 4 — Inspect results

```bash
cat "$RUN/report.json"
```

Inspect the highest-scoring events.

```bash
head -20 "$RUN/events.csv"
```

Inspect the training history.

```bash
cat "$RUN/training/training.json"
```

### Step 5 — Run the tests

```bash
python -m unittest \
  tests.test_auth_only \
  tests.test_pipeline
```

## 5. Run a larger experiment using auth.txt

Once you are comfortable with the smaller experiment, use the original authentication dataset.

```bash
RUN="data/processed/auth-large-$(date +%Y%m%d-%H%M%S)"
```

```bash
python -u -m deepcase_x.auth_only \
  --auth "$LANL/auth.txt" \
  --output "$RUN" \
  --seconds 86400 14400 14400 28800 \
  --limit 20000 \
  --epochs 20 \
  --quantile 0.99 \
  --eps 0.5 \
  --min-samples 5 \
  --seed 7 \
  --device auto
```

This configuration uses:

- 24 hours for training.
- 4 hours for validation.
- 4 hours for calibration.
- 8 hours for evaluation.

It samples up to 20,000 targets per partition while maintaining the eligible historical events.

This larger configuration has not been benchmarked. The current Python preprocessing implementation can take considerable time on the full LANL file and consume substantial memory.

## 6. How to evaluate without attack labels

For your research, I recommend separating anomaly detection evaluation from clustering evaluation.

| Metric | What it measures |
|---|---|
| Validation NLL | Ability to learn authentication behavior |
| Anomaly rate | Volume of suspicious events |
| Silhouette score | Separation between discovered clusters |
| Cluster coverage | Percentage of suspicious events grouped |
| Noise ratio | Percentage of isolated anomalies |
| Cluster stability | Consistency across repeated experiments |
| Analyst review | Whether detected patterns warrant investigation |

The current experiment achieved **67.35% cluster coverage** among flagged events.

I recommend running a sensitivity analysis with the following configurations.

| Experiment | Quantile | EPS | Min samples |
|---|---:|---:|---:|
| A | 0.95 | 0.5 | 5 |
| B | 0.99 | 0.5 | 5 |
| C | 0.995 | 0.5 | 5 |
| D | 0.99 | 0.3 | 5 |
| E | 0.99 | 0.7 | 5 |

This will help determine how sensitive your findings are to the anomaly threshold and clustering parameters.

**Important research limitation:** Excluding red team labels does not guarantee that the authentication data is attack-free. Actual malicious activity may already exist within the training and evaluation periods. Without independent ground truth, precision, recall, F1 and attack detection rates cannot be established.

Your defensible research objective is to evaluate how effectively DeepCASE-X learns authentication behavior, identifies unexpected events and groups similar suspicious contexts for security analyst investigation.