# NVIDIA GPU setup and Experiment 1

`--device auto` (default) chooses CUDA when available. Use `--device cuda` to
require GPU execution; it never silently falls back to CPU. `--device cpu` keeps
the CPU path. Each run prints the selected device and records it in its metrics.

Training, calibration scoring, graph embeddings, and hybrid attention optimization
run on the selected device. Graph caches remain on CPU and only each batch is
transferred. Nearest-neighbor scoring and DBSCAN remain on CPU. Checkpoints save
CPU tensors so GPU runs can be loaded on either CPU or GPU. Floating-point and
CUDA reduction differences can produce different results from historical CPU runs.

## Install the CUDA build

From the repository root, using the existing Python 3.12 environment:

```bash
source .venv/bin/activate
python -m pip install --upgrade 'torch==2.15.0+cu132' --index-url https://download.pytorch.org/whl/cu132
python -m pip install -c requirements/constraints-python312-cu132.txt -e ./deepcase
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; x = torch.ones(1, device="cuda"); print(torch.__version__, torch.cuda.get_device_name(0), x.item())'
```

The official wheel index lists a Python 3.12/Linux x86-64 CUDA 13.2 wheel:
<https://download.pytorch.org/whl/torch/>. `nvidia-smi` verifies the driver; Python's
CUDA check verifies that this environment has the matching GPU-enabled runtime.
The CUDA constraints retain the CPU-tested dependency versions while selecting
the CUDA torch build; GPU execution still needs verification on the target host.
Do not apply the CPU constraints file to a GPU environment.

## Optional small GPU validation

```bash
python -m unittest tests.test_device -v
```

This uses synthetic graphs for baseline training/scoring and hybrid
training/attention/clustering. CUDA tests skip if CUDA is unavailable, so run the
assertion above first. No full experiment runs during these tests.

## Experiment 1: preserved GRU/GraphSAGE nearest-neighbor baseline

```bash
python -m deepcase_x.baselines.gnn_exp1.main \
  --cache data/processed/lanl/graph_cache/graphs.pt \
  --output "experiments/runs/exp1-gpu-$(date +%Y%m%d-%H%M%S)" \
  --epochs 30 --batch-size 128 --device cuda
```

This trains the preserved experiment, fits its reference interpreter, tunes the
threshold on development labels, and saves `model.pt`, `interpreter.npz`,
`validation.npz`, and `metrics.json`. Early stopping remains three epochs without
calibration improvement; 30 is an upper bound. These are development/tuning metrics,
not the later held-out evaluation. The later raw-log evaluation command also
accepts `--device cuda`.

This command is the `deepcase-gnn-exp1` baseline. The newer attention/DBSCAN hybrid
uses `deepcase-train ... --device cuda` followed by `deepcase-cluster ... --device cuda`.
