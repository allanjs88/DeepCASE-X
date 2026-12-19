# EXP-2-Auth-Only

Run from DeepCASE-X with the existing virtual environment. Each run needs a fresh directory.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/deepcase/src"
run="data/processed/auth-review-$(date +%Y%m%d-%H%M%S)"
python -u -m deepcase_x.auth_only \
  --auth ../DeepCASE/example/data/lanl/auth_150000_154000.txt \
  --output "$run" --seconds 1800 300 300 1200 --limit 5000 \
  --device cuda --epochs 10 --quantile 0.99 --eps 0.5 --min-samples 5
cat "$run/report.json"
head -11 "$run/events.csv"
python -m unittest tests.test_auth_only tests.test_pipeline
```

1. Preprocessing reads time-ordered, headerless nine-column LANL auth. It keeps remote LogOns with known hosts. The four durations start at the first timestamp. They cover fitting, early stopping, calibration and evaluation in order. Rows beyond their sum are skipped. A seeded reservoir samples up to the limit per period. All eligible rows update history. Only fit categories enter the vocabulary. Later unknowns share one token.
2. RollingGraph uses the prior 300 seconds, excluding simultaneous events. It keeps up to ten source tokens per host. History continues across periods. The first period begins with empty history.
3. The GRU and GraphSAGE encode histories and neighbors. Attention and the event decoder predict the observed category from context. The category combines authentication method, logon type, action, result and whether the users differ. The existing trainer calls the early-stopping period calibration in training/training.json. The third period stays separate for threshold selection. CUDA is the default. The command checks the GPU before scanning and stops if unavailable. Each run builds training_graphs.pt from raw auth in a fresh output directory. Check provenance.json for the raw path, graph path, digest and training device. No prior cache, vocabulary, checkpoint or red team file is loaded. Scoring runs on CPU.
4. The auth-only interpreter flags negative log probabilities strictly above the third period's empirical percentile. Ties and distribution shifts affect the flag rate. DBSCAN uses Euclidean distance on the observed category one-hot vector, normalized attention-weighted history without padding, and historical pair features (log counts of events and users, failure fraction and scaled recency). At eps 0.5 distinct known categories cannot join. User and host IDs are review metadata.

In events.csv, blank clusters are unflagged and -1 means isolated or insufficiently dense. Review each group's highest scores alongside random unflagged events. Compare flagged and calibration rates, unseen categories, cluster sizes and isolated counts across time windows. Silhouette excludes noise and is null when undefined. It measures separation only. Unknown categories can inflate scores or group unrelated activity. Neither period is guaranteed clean. Attack precision and recall require independent labels.

For a broader run use auth.txt with --seconds 86400 14400 14400 28800 and a new output path. This scans a much larger prefix. The limit caps retained targets, not scan time. Large flagged sets can require quadratic memory for clustering. Keep outputs private because they include user and host identifiers.

## Review a completed run

From DeepCASE-X, build the dashboard and serve both the UI and API on localhost. Set RUN to the completed directory you want to review.

```bash
npm --prefix web run build
export DEEPCASE_WEB_DIR="$PWD/web/dist"
export DEEPCASE_REVIEW_MODE=auth-only
export DEEPCASE_TRAINING_DIR="$RUN"
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ and check the run name. EXP-2-Auth-Only reads report.json, training/training.json and events.csv. It hides the labeled routes to keep experiments separate. The event search filters the table within the selected group. Connections cover the entire group.

For EXP-1-GNN-Baseline, restart with DEEPCASE_REVIEW_MODE=exp1 and set DEEPCASE_TRAINING_DIR to a baseline export with metrics.json, event-review.json and embedding-clusters.json.
