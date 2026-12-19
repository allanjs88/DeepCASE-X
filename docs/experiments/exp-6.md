# EXP-6 full-coverage training

All three models train on every eligible remote LogOn in a prefix of the same chronological LANL auth stream. The first event is at second 1. Cutoffs use elapsed seconds from dataset time zero and exclude the right endpoint.

| Model | Fit interval in seconds | Targets per epoch |
| --- | --- | ---: |
| EXP-6A | [0, 147600) | 10,705,481 |
| EXP-6B | [0, 604800) | 42,369,279 |
| EXP-6C | [0, 2592000) | 190,666,680 |

All models validate on [2592000, 3024000), days 31–35, with 31,502,557 targets. Days 36–45 are reserved for a later clustering comparison and days 46–58 for later matching. This launcher runs training and validation only. No external labels or earlier models are used. The nested prefixes overlap. Equal epochs give larger training sets more optimizer updates, so this is a data-volume comparison, not a fixed-compute comparison.

## Controls

From DeepCASE-X on the local GPU machine, use the following commands.

```bash
bash run_exp6.sh status
tail -F data/processed/exp6-full-20261217/{A,B,C}.log
```

Ctrl+C exits the log viewer. To pause all jobs and later resume them from the most recent saved shards, use these commands separately.

```bash
bash run_exp6.sh stop
bash run_exp6.sh start
```

The three transient systemd user services survive terminal closure. Logout or reboot may end them. Start again after signing in. Suspend pauses progress. The services share the GPU and disk cache. Do not replace the input, index, code or cache while training. The cache writer stops on low disk space (15 GiB guard). If a service stops, inspect its log before restarting.

## Protocol

The native index records original byte offsets and cumulative eligible counts. It records category first appearances to derive a separate vocabulary at each training cutoff. Training and validation read five-minute shards, each with a full five-minute causal lookback, excluding all simultaneous events. Shared compressed graph files contain chronological token IDs. Each model maps categories introduced after its cutoff to the unknown token before model input. The encoder uses the same inputs as the existing GRU and GraphSAGE model.

The training order shuffles shards per epoch with seed 7 and preserves time order inside a shard. The maximum batch size is 1,024. Adam starts at 0.003 and gradients are clipped at 5. The trainer checks event totals every phase and runs ten epochs. It selects the lowest validation NLL. Compare validation losses cautiously because the vocabulary sizes can differ. A common downstream review population is needed to assess grouping quality.

Each variant has its own folder under data/processed/exp6-full-20261217. Check config.json for counts and cutoffs. progress.json and resume.pt update after the first shard, every ten shards and at phase boundaries. Interrupted work following the last checkpoint is repeated. training.json and model.pt appear after the first completed validation. A final progress phase of complete indicates all ten epochs finished. Only load trusted local checkpoints.

For tests use `PYTHONPATH=deepcase/src .venv/bin/python -m unittest tests.test_exp6`.

## Experiment monitor and classification

Open http://127.0.0.1:8007 for archived EXP-1 through EXP-5 summaries and live EXP-6A/B/C training. To rebuild and restart the monitor separately from the trainers, run from DeepCASE-X:

```bash
(cd web && node_modules/.bin/tsc --noEmit && node_modules/.bin/vite build monitor --outDir ../dist-monitor --emptyOutDir)
.venv/bin/python -m uvicorn api.monitor:app --host 127.0.0.1 --port 8007
```

The monitor reads data/processed/exp6-full-20261217. It polls saved progress every 15 seconds. Percentages refer to the current phase of the epoch. Saved time reflects checkpoint writes. The selector lists the last 20 checkpointed training blocks in shuffled order. Graph selection stays fixed during refresh. Choose Latest saved block to move forward. The default example favors eight hosts for readability. Use Previous, Next or the 1-based block position to inspect others.

The graph reads directed edges, node features and GRU sequences from the cache. It reconstructs host names, source line and historical pair counts from the corresponding raw authentication rows. S and D mark target endpoints. The target arrow is excluded from the history. No model inference runs in this display. Older experiment tabs show saved training and cluster summaries when available. 

Select a run, then choose **Training results** or **Clusters & classification**. Select a cluster, check at least one inspected row, enter a reviewer and decision, and save. The decision applies to the cluster within that run. Noise and low-confidence referrals require individual decisions. Freezing permanently locks the review and enables later-event evaluation. EXP-3 through EXP-5 share the existing review databases with the separate review apps.

Run these commands from DeepCASE-X before starting the monitor or restart the monitor afterward to discover new exports.

```bash
PYTHONPATH=deepcase/src .venv/bin/python -m api.import_reviews
PYTHONPATH=deepcase/src .venv/bin/python -m deepcase_x.exp6_review
```

The first command imports saved EXP-1 embedding assignments and EXP-2 flagged rows into separate databases under data/processed/monitor-reviews. The second uses CUDA and each completed EXP-6 checkpoint to generate a preview under exp6-full-20261217/preview. Existing previews are skipped. The preview includes every eligible target in [3024000, 3024060) for review and [3888000, 3888060) for later evaluation, each with five minutes of prior context. These short windows do not represent full-period results. Training stays unchanged.
