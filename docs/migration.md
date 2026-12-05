# Migration from deepcase-test-exp1

## Source mapping

| Previous location | New implementation |
| --- | --- |
| `deepcase/hybrid_deepcase/model.py`, `graph_encoder.py` | `deepcase/src/deepcase_x/context_builder/` |
| `deepcase/hybrid_deepcase/interpreter.py` | `deepcase/src/deepcase_x/interpreter/graph.py` |
| `deepcase/hybrid_deepcase/main.py` | Independent `training/train.py` and `interpreter/cluster.py` |
| `deepcase/hybrid_deepcase/original/` | `deepcase/src/deepcase_x/vendor/original/`, unchanged |
| `deepcase-gnn-exp1/graph_generation/` | Shared `deepcase/src/deepcase_x/preprocessing/` |
| `deepcase-gnn-exp1` model/interpreter/evaluator | `deepcase/src/deepcase_x/baselines/gnn_exp1/` |
| `api/`, `web/` | Independent applications with updated artifact paths |
| Prepared data and saved runs | Ignored `data/processed/` and `experiments/runs/`, with checksum manifest |

Original source directories are preserved. The new import namespace `deepcase_x`
avoids collisions with both original `deepcase` and experimental `hybrid_deepcase`.
No symlinks to the old repository or environments are required.

## Intentional changes

Training produces a model independently of clustering. Clustering reads frozen
weights; it can run against a compatible cache without retraining. New checkpoints
embed training history and smoke-run status. Review outputs retain the exact
checkpoint for independent graph export. New artifacts record source hashes and
input/checkpoint SHA-256 hashes. Outputs refuse nonempty directories; training
accepts an existing empty directory for SageMaker's native model directory.

Historical split defaults and model architecture are retained. Preprocessing split
boundaries are configurable; hybrid review's development upper boundary is now a
CLI parameter. The preserved baseline continues to use its historical evaluation
boundary. Baseline labels tune its novelty threshold; hybrid labels remain review
metadata only.

API liveness no longer depends on optional baseline files. Readiness validates the
hybrid summary. The browser preserves both review views with an explicit baseline
label. Artifact paths are configurable, and packaged model code no longer derives
input paths from the old repository layout.

## Artifact policy

The migrated local artifacts are byte-for-byte copies listed in
`data/manifests/migration.json`. Historical provenance inside those files is not
rewritten. They are not staged in Git. Raw LANL logs, virtual environments,
node_modules, compiled filters, and repository metadata were not copied.

The new local virtual environment was installed independently, and frontend
packages were installed from the package store with the existing lockfile. Existing
icons in `images/` were retained.

## Validation and remaining scope

See `experiments/reports/migration-validation.md` for performed checks. Initial
runtime is CPU. Docker image builds, ECR pushes, AWS job submission, IAM/network
provisioning, authenticated application hosting, and online inference are not part
of the completed local migration. Use `deployment/sagemaker/README.md` to prepare
the account-specific deployment.
