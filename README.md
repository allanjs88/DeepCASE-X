# DeepCASE-X

**EXP-1-GNN-Baseline** uses labeled evaluation. [EXP-2-Auth-Only](docs/auth-only.md) uses unlabeled authentication events and DBSCAN.

[EXP-3-Semi-Supervised-GNN](docs/experiments/exp-3.md) adds GraphSAGE to the original DeepCASE GRU encoder while preserving its clustering and analyst review workflow.

[EXP-4-Auth-Only-Continuous](docs/experiments/exp-4.md) processes all eligible remote logons in consecutive review and evaluation windows.

[EXP-5-Auth-Only-Full-Window](docs/experiments/exp-5.md) retains every eligible remote LogOn in all four periods of a selected interval.

[EXP-6 full-coverage training](docs/experiments/exp-6.md) compares 41 hours, seven days and 30 days on a common validation interval.

[EC2 GPU proposal and presentation runbook](deployment/ec2/gpu-proposal.md)

[EC2 CPU proposal and Free plan rehearsal](deployment/ec2/cpu-proposal.md)

Graph-aware DeepCASE for batch experiments and analyst review: causal graph
preprocessing → GRU/GraphSAGE/attention training → frozen-weight attention
optimization and DBSCAN clustering → FastAPI and React review UI.

The hybrid produces **unlabeled clusters**, not attack decisions. Red Team labels
are review overlays. The preserved nearest-neighbor baseline has separate
classification results and must not be confused with the hybrid.

## Repository

| Directory | Responsibility |
| --- | --- |
| `deepcase/src/deepcase_x/` | Installable Python package: preprocessing, context builder, interpreter, training, evaluation, and named baseline |
| `data/` | Dataset manifests and ignored local raw/processed data |
| `experiments/` | Configuration, reports, and ignored local run artifacts |
| `api/` | Independent, read-only FastAPI results service; no PyTorch dependency |
| `web/` | React/TypeScript cluster, attention, graph, and baseline explorers |
| `deployment/` | CPU/GPU containers and SageMaker request generation |
| `tests/` | Model, causality, pipeline, and deployment adapter checks |
| `docs/` | Architecture and migration notes |

## Install locally

Run from the repository root. Python 3.12 and GCC are required for the full data
pipeline. Training and model inference support `--device auto|cpu|cuda`. The default `auto`
uses CUDA when available. See [GPU setup](docs/gpu.md) for NVIDIA installation
and Experiment 1 commands. CPU remains supported.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c requirements/constraints-python312-cpu.txt -e ./deepcase -e ./api
cd web
pnpm install --frozen-lockfile
cd ..
```

The shared local environment is convenient for development. The API and model
remain separately installable and use separate deployment images.

## Review existing results

The local migration copied the two saved hybrid runs, baseline model/evaluation
artifacts, vocabulary, selected-event CSV, and prepared graph cache. They are
ignored by Git. A fresh clone needs these artifacts restored separately; see
[data/README.md](data/README.md). Raw LANL logs were not copied.

From the repository root, in separate terminals:

```bash
source .venv/bin/activate
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

```bash
cd web
pnpm dev
```

Open <http://127.0.0.1:5173>. Default artifacts:

- Hybrid: `experiments/runs/hybrid/`
- Baseline: `experiments/runs/baseline-gnn-exp1/evaluation/`

Set `DEEPCASE_CLUSTERS_DIR` and `DEEPCASE_RESULTS_DIR` to absolute directories
before starting the API to select other results. `/api/health` reports process
liveness; `/api/ready` checks that the hybrid cluster summary can be read. The
baseline is optional for hybrid readiness. This service has no authentication;
use it locally until an authenticated deployment is configured.

## Train and cluster separately

```bash
deepcase-train \
  --cache data/processed/lanl/graph_cache/graphs.pt \
  --output experiments/runs/my-model --epochs 10

deepcase-cluster \
  --cache data/processed/lanl/graph_cache/graphs.pt \
  --model experiments/runs/my-model/model.pt \
  --output experiments/runs/my-review
```

Training saves `model.pt` and `training.json`. Clustering loads frozen weights and
saves `clusters.csv`, `clusters.json`, `attention.npz`, `graph_views.json`, an exact
copy of `model.pt`, and a final `COMPLETE` marker. Attention variables are optimized;
model weights are not retrained. Nonempty output directories are refused.

For a short smoke run, add `--epochs 1 --limit 32` to training, and
`--iterations 2 --limit 16` to clustering. Smoke status propagates from new training
checkpoints to review metadata. Existing `migration-smoke-*` folders are only
verification artifacts, not benchmark results.

Local defaults resolve from `DEEPCASE_HOME`, or the current directory when unset.
Explicit CLI paths work independently of the checkout location. Use `--help` on
any command for options. `experiments/configs/lanl.json` records the historical
configuration and is consumed by the SageMaker request generator; local commands
accept the equivalent explicit flags.

## Build data from raw logs

```bash
deepcase-preprocess \
  --auth data/raw/lanl/auth.txt \
  --redteam data/raw/lanl/redteam.txt \
  --predictions data/processed/lanl/predictions_matched.csv \
  --vocabulary data/processed/lanl/vocabulary.json \
  --output data/processed/lanl/graph_cache-new
```

Time boundaries, sample limits, and seed are CLI parameters. Historical windows
remain `[t-300, t)`, excluding the target and all same-timestamp events. The
vocabulary and selected-event list are versioned inputs, not regenerated by this
command. See [data documentation](data/README.md).

## Preserved baseline

```bash
python -m deepcase_x.baselines.gnn_exp1.main \
  --cache data/processed/lanl/graph_cache/graphs.pt \
  --output experiments/runs/baseline-new --epochs 10

python -m deepcase_x.baselines.gnn_exp1.evaluate \
  --model-dir experiments/runs/baseline-gnn-exp1 \
  --auth data/raw/lanl/auth.txt --redteam data/raw/lanl/redteam.txt \
  --events data/processed/lanl/predictions_matched.csv \
  --output experiments/runs/baseline-evaluation-new
```

The baseline tunes its novelty threshold using development labels. Later-event
evaluation uses frozen weights, reference vectors, scaling, and threshold. The
hybrid's clusters do not inherit those detection metrics.

## Verify

```bash
python -m unittest discover -s tests -t . -v
python -m unittest api.test_api -v
python -m pip check
cd web && pnpm build
```

Tests use synthetic data and temporary directories. They do not require the full
LANL logs. See [migration notes](docs/migration.md) and
[SageMaker deployment](deployment/sagemaker/README.md).

The complete AWS setup history and next steps are in the [SageMaker walkthrough](docs/sagemaker-setup-walkthrough.md). Deployment values live in the ignored `.env`; `.env.example` provides placeholders.

For presenting from another Mac, see [macOS presentation access](docs/macos-presentation-access.md) for installation, AWS login, the localhost tunnel, and shutdown commands.
