# Model package

Install with `python -m pip install -e ./deepcase` from the repository root.
Import name: `deepcase_x`; distribution name: `deepcase-x`.

- `preprocessing/`: raw-log extraction, causal graph generation, cached datasets.
- `context_builder/`: GRU/GraphSAGE encoder and original attention/event decoders.
- `training/`: context-builder fitting and independent training artifacts.
- `interpreter/`: graph-ID adapter and frozen-weight batch clustering.
- `evaluation/`: exact model-input graph export for the results API.
- `baselines/gnn_exp1/`: preserved nearest-neighbor novelty implementation.
- `vendor/original/`: unchanged original modules, MIT license, and provenance hashes.

The hybrid changes the initialization of attention using host-pair graph context.
DBSCAN operates on attention-weighted event-token vectors, not GraphSAGE embeddings.
Attention optimization can reduce dependence on graph initialization; contribution
claims require ablations. Padding remains in vectorization as in original DeepCASE.

Cluster IDs are local to one run; -1 includes low confidence and DBSCAN noise.
Analyst scoring, online inference, and hybrid detection metrics are not implemented.
Runtime uses `--device auto|cpu|cuda`; scikit-learn clustering and nearest-neighbor
search remain on CPU. The API does not install this
package. See the root README for runnable commands and the tests for behavioral
contracts.
