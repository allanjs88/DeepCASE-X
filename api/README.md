# Results API

Independent read-only FastAPI application; it loads CSV/JSON, not PyTorch models.
From the repository root:

```bash
python -m pip install -e ./api
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Configuration is read at startup:

| Variable | Default relative to repository root |
| --- | --- |
| `DEEPCASE_CLUSTERS_DIR` | `experiments/runs/hybrid` |
| `DEEPCASE_RESULTS_DIR` | `experiments/runs/baseline-gnn-exp1/evaluation` |

`/api/health` is liveness with no artifact dependency. `/api/ready` validates the
hybrid summary, independent of baseline availability. `/api/clusters` and
`/api/clusters/{cluster_id}/events` serve review data; `/api/graphs/{input_line}`
serves historical model-input graphs. Baseline routes are `/api/summary`,
`/api/events`, `/api/events/{input_line}`, and `/api/connections`.

The API reads local artifact directories. For AWS, synchronize a completed S3 run
to the service's local artifact directory before startup; direct S3 reads and run
selection are not implemented. Mount artifacts read-only in the API container.
Filters and pagination operate in memory, suitable for the current experiment
sizes. Missing data returns 503. There is no authentication; public hosting needs
an authenticated ingress before exposing the host/account metadata.

Run tests from the root with `python -m unittest api.test_api -v`.

## Experiment 1 training results

Set `DEEPCASE_REVIEW_MODE=exp1` and `DEEPCASE_TRAINING_DIR` to a downloaded training
run. `/api/training` serves its validated metrics and selected provenance fields;
`/api/training/plot` serves its saved PNG. In this mode `/api/ready` checks training
metrics and does not require hybrid clusters or `predictions.csv`.
The default `hybrid` mode retains the existing readiness behavior.
See [application workflow](../docs/application-workflow.md) for local commands
and the planned separate prediction/SOC tagging section.
