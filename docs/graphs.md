# Historical graph explorer

Select an event inside a hybrid cluster to inspect its saved model-input graph.
Historical edges aggregate directed connections in `[t-300, t)`; the separate
highlighted target is not included in that history. Same-timestamp events are
excluded. Host histories show the latest 10 category tokens with padding retained.

Source and destination host names are available. Other hosts use snapshot-local
anonymous labels because the historical cache does not retain their names or
individual event timestamps. Graphs are bounded snapshots, not the entire network.
Optimized attention is displayed for the source host's history only.

`deepcase-cluster` exports `graph_views.json` automatically. To export a migrated
run without training:

```bash
deepcase-export --run experiments/runs/hybrid \
  --cache data/processed/lanl/graph_cache/graphs.pt
```

Export verifies model/cache vocabulary, event identity, source tokens, and target
category. The independent API serves `/api/graphs/{input_line}` from the directory
selected by `DEEPCASE_CLUSTERS_DIR`. It does not import PyTorch.
