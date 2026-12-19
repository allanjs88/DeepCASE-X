# EXP-3-Semi-Supervised-GNN

**Local implementation.** Preserve the original DeepCASE workflow and measure the effect of adding GraphSAGE to its GRU encoder. The GRU encodes each host’s event history. GraphSAGE combines these histories across connected hosts to give the attention decoder both temporal and graph context.

## Run locally

Use the existing CUDA virtual environment from DeepCASE-X. The command requires a working NVIDIA GPU. Each run gets a new directory.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/deepcase/src"
RUN="$PWD/data/processed/exp3-auth-$(date +%s)"
python -u -m deepcase_x.exp3 \
  --auth ../DeepCASE/example/data/lanl/auth.txt --output "$RUN" \
  --seconds 1800 300 300 1200 --limit 5000 --epochs 10 \
  --iterations 100 --confidence 0.2 --eps 0.1 --min-samples 5 --seed 7
cat "$RUN/report.json"
```

The four durations cover fit, validation, analyst review and later evaluation, in that order. The limit is a per-period reservoir sample cap. All eligible remote LogOns update the 300-second history. For the 40-hour configuration use a fresh directory, `--seconds 86400 14400 14400 28800 --limit 20000 --epochs 20`. The trainer calls validation “calibration” in its logs. No anomaly cutoff is applied.

## Open a completed run

Set RUN to the directory with review.sqlite if reopening an experiment. These commands serve the built UI and API together.

```bash
# Start from DeepCASE-X or its api/ directory.
if [ -f ../web/package.json ] && [ -f ../api/main.py ]; then cd ..; fi
test -f "$RUN/review.sqlite" || echo "Set RUN to the completed EXP-3 directory before starting"
npm --prefix web run build
export DEEPCASE_TRAINING_DIR="${RUN:?Set RUN to the completed EXP-3 directory}"
export DEEPCASE_REVIEW_MODE=exp3
export DEEPCASE_WEB_DIR="$PWD/web/dist"
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8003
```

Open http://127.0.0.1:8003/. Keep this single-user service on localhost. The reviewer name is self-reported and the database contains identifying authentication metadata.

1. Select a cluster and expand source histories. The number beside each historical category is its attention weight. Check several examples across pages, including different sources, destinations and times. A cluster decision applies to every member.
2. Enter your name and select inspected rows. Scores are 0 benign, 1 low, 2 suspicious and 3 malicious. Mixed and defer leave the group unscored. Individual referrals accept one row at a time. Unknown categories receive a separate queue because they share a single unknown token.
3. Save the decision. The newest decision supersedes earlier decisions and the history remains in review.sqlite. Checked examples count as direct judgments, other members inherit the cluster score.
4. Freeze only after completing the intended review. This permanently locks decisions for this run. Later vectors are matched in advance without fitting on them. The API hides these rows and computes inherited scores only after the lock. The local database itself is not blinded. A later event must match exactly one cluster within the L1 radius, with the same target category and an approved score. Multiple candidate clusters, missing scores and unmatched events require manual review. Individual referral decisions never propagate.
5. Inspect later events in the dashboard or retrieve pages from `/api/training/events?phase=future&offset=0&limit=100`. Score coverage measures how often decisions transfer. Establish correctness through independent review. This implementation evaluates a fixed later period and does not run live inference.

Run regression tests with `python -m unittest tests.test_exp3 tests.test_auth_only tests.test_pipeline` after setting PYTHONPATH as above.

## Scope

Use raw LANL auth only. Build causal graphs and a fit-period vocabulary from scratch. Train on the local GPU without Red Team files, labeled exports or checkpoints derived from them. The observed authentication category supplies the training target. Analysts supply security judgments after clustering.

| Characteristic | Original DeepCASE | EXP-3 (GRU + GraphSAGE) |
| --- | --- | --- |
| Self-supervised context learning | Yes | Yes |
| GRU encoder | Yes | Yes |
| GNN | No | GraphSAGE |
| Attention mechanism | Yes | Yes |
| Encoder-decoder | Yes | Yes |
| Optimized attention query for clustering | Yes | Yes |
| DBSCAN | Yes | Yes |
| Predictable events eligible for clustering | Yes | Yes |
| High-NLL filter before clustering | No | No |
| Analyst cluster classification | Yes | Yes |
| Automatic propagation of analyst scores | Yes | Yes |

**Clustering eligibility.** EXP-3 follows DeepCASE’s confidence rule. Every sequence reaches the attention query, including predictable events. A high negative log-likelihood (NLL) is never required for clustering.

## Workflow

1. **Learn context.** Fit the GRU, graph encoder and attention decoder on earlier authentication activity. Select a checkpoint on a separate validation period. Keep later events separate for testing propagation.
2. **Query attention.** Freeze the model. For every review sequence, optimize attention for the observed event and record the resulting confidence. Route sequences below the confidence threshold to individual review. A confident prediction can still describe malicious activity.
3. **Group similar contexts.** Within each target category, run DBSCAN on attention-weighted context vectors using L1 distance. Keep DBSCAN noise and low-confidence sequences in separate review queues. Report their counts separately.
4. **Collect analyst judgments.** Show representative sequences, timestamps, host relationships and context. Let the analyst assign a risk score, defer a decision or mark a mixed cluster for further review. Record the run, cluster, reviewed examples, decision, reviewer and timestamp.
5. **Propagate reviewed scores.** Apply an approved score to cluster members. For future sequences, require sufficient confidence and a match to a reviewed cluster of the same category within the configured distance. Refer ambiguous, unmatched or unreviewed cases to an analyst. Keep direct and inherited decisions distinguishable. Scope scores to a specific model and clustering run.

## Evaluation

Compare original DeepCASE and EXP-3 on the same authentication sequences, with the same time splits, confidence threshold, DBSCAN settings and analyst review budget. The graph encoder is the intended difference between the two systems.

- Measure cluster coverage, low-confidence referrals, DBSCAN noise and analyst review time.
- Freeze analyst decisions before evaluating later events. Measure the fraction receiving an inherited score and independently review a sample for agreement.
- Report analyst agreement separately from attack detection accuracy. Without independent attack labels, attack precision and recall remain unknown.

## Implementation references

- [Original DeepCASE paper, Section III](https://vm-thijs.ewi.utwente.nl/static/homepage/papers/deepcase.pdf#page=5) and [upstream implementation](https://github.com/Thijsvanede/DeepCASE)
- [Existing optimized attention adapter](../../deepcase/src/deepcase_x/interpreter/graph.py) and [hybrid model](../../deepcase/src/deepcase_x/context_builder/model.py)
