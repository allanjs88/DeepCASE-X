# EXP-5-Auth-Only-Full-Window

This targeted experiment tests the GRU and GraphSAGE workflow when unusual activity can already be present in unlabeled training data. It uses only the nine-column raw authentication slice. Selection of the interval was informed by known activity times, so the results cannot estimate detection performance on randomly chosen periods.

[Larroche, page 10](https://superviz.inria.fr/assets/pdf/anubis26/ESORICS_2026_paper_1002.pdf#page=10) recommends training on the first 41 hours and testing on the remaining activity. That design keeps the first recorded activity outside fitting. EXP-5 deliberately studies a different training condition.

| Phase | Inclusive dataset seconds | Remote LogOns |
| --- | --- | ---: |
| Fit | 150600–150959 | 24,195 |
| Validation | 150960–151019 | 4,548 |
| Cluster review | 151020–151199 | 11,809 |
| Later matching | 151200–151679 | 36,413 |

The start argument uses absolute dataset seconds, independent of the slice’s first row. The four durations are consecutive. No reservoir sampling is applied. History starts empty at the selected boundary and then continues across splits. The vocabulary comes from fit events alone. Line numbers refer to the selected input file. The first recorded activity is within fitting. Training examples never become review targets in this run.

## Reproduce from DeepCASE-X

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/deepcase/src"
RUN="$PWD/data/processed/exp5-auth-$(date +%s)"
python -u -m deepcase_x.exp5 \
  --auth ../DeepCASE/example/data/lanl/auth_150000_154000.txt \
  --output "$RUN" --start 150600 --seconds 360 60 180 480 \
  --epochs 10 --batch-size 256
cat "$RUN/report.json"
```

Keep windows short enough to hold all graphs in memory. The same raw events occur in the longer slice, so do not concatenate both inputs.

## Analyst review

```bash
npm --prefix web run build
DEEPCASE_TRAINING_DIR="$RUN" DEEPCASE_REVIEW_MODE=exp5 DEEPCASE_WEB_DIR="$PWD/web/dist" \
  .venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8006
```

Use the [EXP-3 review procedure](exp-3.md). Finalize judgments before exploring cluster-specific external matches. The review lock is permanent for this run. No external labels enter the application.
