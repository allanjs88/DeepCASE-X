# Application workflow: experiments and SOC review

## Agreed product direction

The application will have two sections using the same code locally and on AWS.
Local development supports small training runs; SageMaker runs full training.

### 1. Experiment results

Select an experiment and eventually a versioned run to review its training
configuration, provenance, loss history, checkpoint, metrics, and plots. Keep
training/calibration/development results distinct from later-event evaluation.
Different experiments may produce different artifacts and must be clearly named.

Current implementation scope is **Experiment 1 training results only**, using the
completed SageMaker model's downloaded artifacts. It shows one configured run;
multi-run selection and comparison are future work. No retraining is needed.
The existing hybrid and later-event views remain available in hybrid mode.

### 2. Predictions on new event batches and SOC cluster review (planned)

1. Submit a group of authentication events with its source/schema metadata.
2. Validate and preprocess the batch using the selected model's vocabulary and
   causal context rules, then convert events to graphs.
3. Load the frozen model and its interpreter artifacts to produce scores and
   decisions. Do not fit a new threshold from incoming labels.
4. For a model that supports clustering, group compatible event representations
   and present cluster members, confidence, context, and provenance to SOC users.
5. Let authenticated analysts assign or revise cluster tags; persist the actor,
   timestamp, model/run, batch, cluster identity, tag, and revision history.

A batch needs enough preceding event history to build valid context. Define
history retention, incomplete-context handling, unknown categories, batch limits,
and model/version compatibility before implementing inference.

Experiment 1's nearest-neighbor interpreter produces novelty scores and binary
alert decisions. TP/FP/FN/TN require evaluation labels; they are not new-event
classes or learned clusters. The hybrid DBSCAN interpreter is separate. Its
cluster IDs are scoped to a run/batch, not stable semantic labels. Analyst tags
are separate annotations and must not silently become model predictions or
training labels. Automatic propagation of tags to future clusters needs an
explicit matching policy and review process.

The prediction service, cluster tagging, authentication, audit storage, and
feedback/retraining workflow are planned, not implemented in this milestone.

## Current Experiment 1 results implementation

The API reads `metrics.json` and optionally `job-description.json` / `results.png`
from `DEEPCASE_TRAINING_DIR`. It never loads model weights. Only selected job
status/timing fields are returned; AWS resource identifiers are not exposed.

- `GET /api/config`: review mode.
- `GET /api/training`: experiment, run, training metrics, history, and provenance.
- `GET /api/training/plot`: saved PNG; returns 404 when no plot exists.
- `GET /api/ready`: in exp1 mode, checks training metrics rather than hybrid data.

Missing or malformed metrics return 503. The UI provides loading, error, and
refresh states. Development metrics are clearly identified as threshold-tuning
results rather than independent test performance.

## Run locally with the downloaded AWS results

From the DeepCASE-X root, in the API terminal:

```bash
set -a
source .env
set +a
export DEEPCASE_REVIEW_MODE=exp1
JOB_NAME=$(python -c 'import json; print(json.load(open("experiments/runs/aws-full/request.json"))["TrainingJobName"])')
export DEEPCASE_TRAINING_DIR="$PWD/experiments/runs/aws-results/$JOB_NAME"
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In another terminal, from the DeepCASE-X root:

```bash
cd web
pnpm dev
```

Open the URL printed by Vite. The default screen displays Experiment 1 training.
In exp1 mode, hybrid and later-event tabs are hidden. The prediction section is
not yet exposed as an operational feature.

## AWS handoff

Use the same results API image with `DEEPCASE_REVIEW_MODE=exp1` and
`DEEPCASE_TRAINING_DIR=/artifacts/training`. Download/extract the chosen completed
run into a read-only mount at that location before starting the service. Serve
the web build with a same-origin `/api/*` route to the API. No GPU is required
for this results-only service. Hosting, authenticated ingress, and artifact
synchronization remain deployment work; no new AWS resources were created here.

## Experiment 1 event and graph explorer (2026-12-10)

The implementation now includes a separate **Experiment 1 events & connections**
tab. It displays the same 2,163 development decisions as the training report,
with outcome filters, host/user/auth-row search, pagination, and frequent target
host pairs. Selecting a row shows the exact cached input graph after applying
the model's context length. Solid edges represent prior events; the dashed edge
is the target. Host selection reveals its historical category sequence.

Unknown neighbor names are explicitly anonymous snapshot-local nodes. The cache
did not preserve those names or individual historical timestamps. Outcome groups
remain distinct from learned clusters. This tab does not claim independent test
performance or cluster maliciousness.

Generate the derived review file without retraining (trusted local cache/model):

```bash
JOB_NAME=$(python -c 'import json; print(json.load(open("experiments/runs/aws-full/request.json"))["TrainingJobName"])')
.venv/bin/python -m deepcase_x.baselines.gnn_exp1.export_review \
  --run "experiments/runs/aws-results/$JOB_NAME" \
  --cache data/processed/lanl/graph_cache/graphs.pt \
  --output "experiments/runs/aws-results/$JOB_NAME/event-review.json"
```

The current full run has already been exported; do not rerun into the same output
file. The exporter checks vocabulary, target categories, labels/order, threshold
application, and confusion counts. It records model, cache, and saved-decision
SHA-256 hashes. The original training archive remains unchanged.

The API reads `event-review.json` from `DEEPCASE_TRAINING_DIR`, verifies its run
identity and outcome counts against the training report, and serves:

- `/api/training/summary`
- `/api/training/events` (outcome/search/offset/limit)
- `/api/training/connections`
- `/api/training/graphs/{input_line}`

Missing or mismatched review data returns 503; an unknown event graph returns
404. Existing hybrid and later-event routes remain separate. Eight API tests,
the production web build, and real-run endpoint checks passed.

These changes are local and have not replaced the running EC2 container. The
existing SageMaker archive does not contain this derived review JSON. Cloud
rollout must publish the new review image plus this new artifact with provenance,
and update the host's read permissions and artifact mount. Do not re-upload the
original metrics/model as a substitute. A repeatable rollout is still required.

The cluster method remains a product choice: either a clearly labeled new
clustering analysis of the Experiment 1 embeddings, or the separate hybrid
attention/DBSCAN experiment. Neither is silently substituted for Experiment 1's
nearest-neighbor alert interpreter. SOC tagging remains future work.

## Selected cluster implementation (2026-12-10)

The user selected exploratory clustering of the current Experiment 1 embeddings.
`cluster_review.py` loads the frozen AWS-trained checkpoint, computes development
representations, applies the saved training normalization, and runs per-category
DBSCAN without labels or alert scores. It produced 10 clusters and 157 unclustered
events. The UI includes members, alert outcomes, category/radius metadata, frequent
target connections, and exact historical graphs. It supplies no invented attention
weights, class probabilities, or SOC labels.

The API checks run/model identity, event-set coverage, and the event export hash
before serving `/api/training/clusters` and `/api/training/clusters/{id}/events`.
The [cluster rollout guide](../deployment/ec2/cluster-rollout.md) records parameters,
validation, new derived artifacts, and the existing-server update procedure.
The v2 image is built locally. AWS authentication expired before the deployed
stack could be compared; cloud rollout is pending authentication and checks.


The exploratory cluster and event graph views were deployed to the existing EC2
server on 2026-12-10. Live endpoint checks passed; the original model and alert
threshold were not changed. These views remain read-only, with no SOC tags or
new-event prediction service implemented yet.
