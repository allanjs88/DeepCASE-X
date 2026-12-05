# Data ownership and reproducibility

Executable data preparation belongs in `deepcase_x.preprocessing`. This folder
holds dataset manifests, schemas, and local data. Raw and processed contents are
ignored by Git; deploy their equivalents to private, versioned S3 prefixes.

## Local paths

- `raw/lanl/auth.txt`: full authentication history; supply separately.
- `raw/lanl/redteam.txt`: Red Team labels; supply separately.
- `processed/lanl/vocabulary.json`: historical category-to-token mapping.
- `processed/lanl/predictions_matched.csv`: historical development/evaluation event
  selection. Extra archived prediction columns are not model inputs.
- `processed/lanl/graph_cache/graphs.pt`: prepared PyTorch Geometric graph cache.
- `manifests/migration.json`: source/destination paths, sizes, and SHA-256 hashes of
  the copied local artifacts, including saved experiment outputs.

The migration copies prepared data and saved runs, not virtual environments,
raw LANL logs, or compiled filters. It has no runtime dependency on the old repo.
A fresh clone needs the ignored artifacts restored from your artifact storage.

## Cache contract

`graphs.pt` contains Python/PyG objects: load only trusted artifacts. The keys are:

- `fit`: `(input_line, timestamp, graph)` training tuples.
- `calibration`: tuples used for early stopping.
- `test`: development graph list; this historical name does not mean held-out test.
- `records`: event metadata aligned with `test`.
- `vocabulary`: category strings mapped to contiguous token IDs; 0 is padding.

Graphs contain host histories, lengths, host features, historical edges, and a
separate target host pair/category. A graph at time `t` uses `[t-300, t)`. Same-time
events are buffered until all targets at that timestamp have been handled.
Training crops host histories to the latest 10 tokens, preserving padding.

Default historical boundaries: training before 118080, calibration from 118080
to before 147600, development from 147600 through 1072594 inclusive. Later baseline
evaluation is strictly after 1072594. Graph construction checks the vocabulary
against the observed pre-development categories. Review clustering accepts a
configurable upper boundary and selects from the cache's development records.

Red Team matches do not train the hybrid or determine its clusters. A nonmatch is
not proof of benign activity. The selected-event sample is not the whole log;
precision/F1 from the baseline describe that sampled population.

## Restore and verify

Restore files to the relative destinations in `manifests/migration.json`. Verify
SHA-256 before loading caches or checkpoints. Raw logs are separately managed.
Historical metadata inside copied artifacts intentionally keeps its original
source paths and hashes. To re-export an old run after moving the data, pass the
new cache path explicitly:

```bash
deepcase-export --run experiments/runs/hybrid \
  --cache data/processed/lanl/graph_cache/graphs.pt
```

New runs record their current inputs and source hashes. No automatic download,
upload, or raw-log scan occurs when importing the package or starting the API.
