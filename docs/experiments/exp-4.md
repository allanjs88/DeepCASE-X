# EXP-4-Auth-Only-Continuous

Use one chronological authentication stream. Choose durations before inspecting outcomes. Every window starts immediately after the previous one. Only the first two windows use reservoir sampling. The model, attention query, analyst review and score propagation follow [EXP-3](exp-3.md).

| Stage | Default elapsed time | Eligible targets |
| --- | --- | --- |
| Fit | First 30 minutes | Up to 5,000 |
| Validation for early stopping | Next 5 minutes | Up to 5,000 |
| Cluster review | Next minute | All remote LogOns |
| Future matching | Next minute | All remote LogOns |

The clock starts at the first input timestamp. Each interval includes its start and excludes its end. The vocabulary is fit on the first period alone. The 300-second graph history continues across all boundaries. Events at the current timestamp are excluded from their own contexts. The last two periods retain every eligible target in memory. Size them according to machine capacity.

## Run from DeepCASE-X

Use a sorted, headerless nine-column auth file and the local CUDA environment.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/deepcase/src"
RUN="$PWD/data/processed/exp4-continuous-$(date +%s)"
python -u -m deepcase_x.exp4 \
  --auth ../DeepCASE/example/data/lanl/auth.txt \
  --output "$RUN" --seconds 1800 300 60 60 --limit 5000 --epochs 10
cat "$RUN/report.json"
```

## Review

Confirm that the last two entries of eligible and sampled agree. Open the dashboard using the same RUN directory.

```bash
npm --prefix web run build
DEEPCASE_TRAINING_DIR="$RUN" DEEPCASE_REVIEW_MODE=exp4 DEEPCASE_WEB_DIR="$PWD/web/dist" \
  .venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8005
```

Inspect the clusters and individually referred examples. Record judgments and freeze only after the intended review is complete. Freezing permanently locks this run. Later matches show how often judgments transfer. Any independent comparison belongs outside this workflow after review is complete.
