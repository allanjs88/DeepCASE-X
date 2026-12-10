# DeepCASE-X: SageMaker AI setup walkthrough

Last updated: 2026-12-09. This records the work completed together and the next
steps. Account-specific values live in the local, Git-ignored `.env` file. This
document contains no AWS credentials or account-specific resource identifiers.

## 1. Objective and current status

First reproduce **Experiment 1**, the GRU/GraphSAGE nearest-neighbor baseline,
as a single-GPU SageMaker training job. Start with the same prepared graph cache
used locally, inspect a short smoke job, then run the full experiment.

The newer attention/DBSCAN hybrid is a separate model. Its clusters and the
baseline's detection metrics must remain separate.

| Stage | Status and evidence |
| --- | --- |
| Clean repository migration | Completed; source, prepared graphs, and saved results copied into DeepCASE-X |
| Local CUDA support | Implemented; user completed an Experiment 1 CUDA run |
| Local plot/report command | Available in the migrated baseline package |
| S3 bucket and graph upload | User confirmed; CLI listed `graphs.pt`, 289487501 bytes |
| Execution role | User supplied CLI output confirming SageMaker trust and the inline dataset/output policy |
| AWS region | User confirmed US East (Ohio), `us-east-2` |
| GPU training quota | Screenshot showed `ml.g5.xlarge` training quota 1, utilization 0 |
| Private ECR repository | User supplied its repository URI |
| Podman | Version 6.2.0; hello-world succeeded |
| AWS CLI authentication | Initial NoCredentials error resolved sufficiently to list the S3 graph object |
| Experiment 1 container adapter | Implemented; six adapter tests passed locally |
| Image build and runtime verification | User confirmed CLI help, PyTorch 2.15.0+cu132, and CUDA runtime 13.2 |
| ECR image push | User confirmed image digest and compressed size 3354549706 bytes; digest stored in `.env` |
| SageMaker GPU smoke job | Completed; NVIDIA A10G CUDA execution confirmed; artifacts downloaded |
| Full SageMaker experiment | Completed; downloaded artifacts and logs reviewed; CUDA on NVIDIA A10G |

The smoke job completed successfully. The full experiment also completed; API/web deployment is next.

## 2. What each AWS service does

| Component | Purpose |
| --- | --- |
| S3 | Stores prepared graphs and experiment outputs |
| IAM execution role | Lets SageMaker read inputs, pull its image, and write outputs/logs |
| ECR | Stores the container image with code and dependencies |
| SageMaker training job | Allocates compute, runs the experiment, saves artifacts, and ends |
| CloudWatch Logs | Provides the training job's console output and errors |

The local AWS CLI uses your login identity. The training job uses the execution
role. Successful local S3 access does not by itself prove that role has access.

## 3. Local configuration and authentication

Work from the **DeepCASE-X** root, not the original `DeepCASE` checkout:

```bash
cd /home/allanmurillo/Documents/src/deepcase/DeepCASE-GNN/DeepCASE-X
```

The real deployment values are in `.env`; `.env.example` contains placeholders.
If starting from a fresh clone, create `.env` from the example and fill in the
values. Do not overwrite an existing `.env`.

Load a trusted, shell-compatible `.env` into your current terminal:

```bash
set -a
source .env
set +a
export AWS_SDK_UA_APP_ID=AWSSkill-SageMaker
```

These variables describe the account, region, role, S3 paths, ECR repository,
image tag, and training instance. Account IDs and ARNs are configuration rather
than passwords, but we keep them out of this shareable walkthrough.

**AWS credentials remain managed by AWS CLI.** Do not put access keys, session
tokens, passwords, or ECR login tokens in `.env`, Markdown, or the container image.
Do not commit `.env`; `.gitignore` excludes it and other `.env.*` files while
allowing `.env.example`. Never print or share the complete environment file.

### Resolve the initial NoCredentials error

Podman was available, but this command initially failed:

```bash
aws sts get-caller-identity --region "$DEEPCASE_AWS_REGION"
```

The error was `NoCredentials`. The browser-based login procedure is:

```bash
aws login --region "$DEEPCASE_AWS_REGION"
```

Choose your intended account/session in the browser, approve CLI access, and
return to the terminal. If the browser does not open, use the URL printed by the
CLI. Then verify:

```bash
aws sts get-caller-identity --region "$DEEPCASE_AWS_REGION"
aws s3 ls "$DEEPCASE_S3_GRAPHS_URI" --region "$DEEPCASE_AWS_REGION"
```

Check that the account matches `DEEPCASE_AWS_ACCOUNT_ID`. The user subsequently
confirmed S3 access with this object listing:

```text
2026-12-05 17:26:58  289487501 graphs.pt
```

The zero-byte entry also shown in that listing is the S3 folder marker.

## 4. Local code migration and GPU run

The source was `Tests/deepcase-test-exp1`. The clean repository separates:

- `deepcase/src/deepcase_x/`: preprocessing, context builder, interpreter,
  training, evaluation, original vendored modules, and the named baseline.
- `data/`: manifests and ignored local raw/processed inputs.
- `experiments/`: configurations, reports, and ignored run artifacts.
- `api/` and `web/`: independent review applications.
- `deployment/`: container definitions and SageMaker adapters.

Both graph-generation code and the prepared cache were copied. Local training
reused the cache; it did not rebuild graphs from raw authentication logs. The
causal `[t-300, t)` window and exclusion of same-timestamp events were retained.

GPU support adds `--device auto|cpu|cuda`. Training and graph embeddings use the
selected device. Nearest-neighbor search and DBSCAN remain on CPU. Saved model
tensors are moved to CPU so checkpoints can be loaded on either device.

The NVIDIA driver was working, but the initial virtual environment had a CPU-only
PyTorch build. The documented upgrade was:

```bash
source .venv/bin/activate
python -m pip install --upgrade 'torch==2.15.0+cu132' \
  --index-url https://download.pytorch.org/whl/cu132
python -m pip install -c requirements/constraints-python312-cu132.txt -e ./deepcase
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
python -m unittest tests.test_device -v
```

Experiment 1 command:

```bash
python -m deepcase_x.baselines.gnn_exp1.main \
  --cache data/processed/lanl/graph_cache/graphs.pt \
  --output "experiments/runs/exp1-gpu-$(date +%Y%m%d-%H%M%S)" \
  --epochs 30 --batch-size 128 --device cuda
```

The completed local run was `exp1-gpu-20261205-171018`:

| Metric | Result |
| --- | ---: |
| Development events | 2,163 |
| Precision | 91.55% |
| Recall | 92.33% |
| F1 | 91.94% |
| False-alert rate among nonmatches | 1.66% |
| TP / FN | 325 / 27 |
| FP / TN | 30 / 1,781 |
| Best epoch / epochs executed | 10 / 13 |

Early stopping restored epoch 10 after three epochs without calibration
improvement. These are development metrics used to tune the threshold, not an
independent later-event evaluation. The saved CPU baseline had 93.31% development
F1; one run does not establish an inherent GPU performance difference.

Generate the report without retraining:

```bash
python -m pip install -e './deepcase[plots]'
python -m deepcase_x.baselines.gnn_exp1.plot_results \
  --run experiments/runs/exp1-gpu-20261205-171018
```

This produces `results.md`, `results.png`, and `results.svg` in the run directory.

## 5. Prepare the S3 input

Initially, the user uploaded `redteam.txt` and `auth_144000_154000.txt`.
The latter name suggests a narrow time slice. If limited to that range, it cannot
reproduce Experiment 1's earlier training history. We therefore chose the prepared
cache for the first AWS experiment.

In S3, the folder structure created was:

```text
<bucket>/deepcase/datasets/lanl-exp1-v1/graphs/graphs.pt
```

Local source:

```text
data/processed/lanl/graph_cache/graphs.pt
```

Console procedure: open the bucket → Objects → create/open `deepcase`, `datasets`,
`lanl-exp1-v1`, and `graphs` → Upload → Add files → select `graphs.pt` → Upload.

The cache includes graph samples, vocabulary, and event metadata. Full raw logs
are not required for this initial cached-graph training job. Leave the original
raw-file uploads in place. The bucket and job use the same region.

## 6. Create the execution role

In IAM: Roles → Create role → AWS service → SageMaker AI →
SageMaker AI – Execution. The guided setup retained the automatically attached
`AmazonSageMakerFullAccess` managed policy and used a dedicated DeepCASE role.
Its actual ARN is stored in `DEEPCASE_SAGEMAKER_ROLE_ARN`.

The managed policy grants broad SageMaker permissions. Its default S3 object
permissions do not cover every arbitrary bucket name, so we supplied an additional
inline policy for this dataset bucket:

| Actions | Resource |
| --- | --- |
| `s3:GetBucketLocation`, `s3:ListBucket` | `arn:aws:s3:::<bucket>` |
| `s3:GetObject` | `arn:aws:s3:::<bucket>/deepcase/datasets/*` |
| `s3:GetObject`, `s3:PutObject`, `s3:AbortMultipartUpload` | `arn:aws:s3:::<bucket>/deepcase/jobs/*` |

The inline policy name used in the instructions was `DeepCASE-Dataset-And-Results`.
Replace `<bucket>` with the configured bucket when reproducing the policy; IAM
JSON does not expand shell variables. Creating a role does not launch compute.
The role ARN was confirmed by the user; a live audit of its policies is pending.

## 7. Check GPU training quota

In Service Quotas, select Ohio → AWS services → Amazon SageMaker → search for:

```text
ml.g5.xlarge for training job usage
```

The user's screenshot showed **applied quota 1**, **utilization 0**, and an AWS
default value of 0. The applied value governs this account. No quota increase was
needed. This is the ordinary training quota, not Spot, endpoint, or notebook usage.
Quota permits a request; it does not guarantee regional capacity at submission time.

## 8. Create the private ECR repository

In ECR, select Ohio → Private repositories → Create repository:

| Setting | Selected value |
| --- | --- |
| Repository | `deepcase-x` |
| Visibility | Private |
| Tag mutability | Immutable |
| Tag exclusions | None |
| Encryption | AES-256 |

The user confirmed the repository URI; it is stored in
`DEEPCASE_ECR_REPOSITORY_URI`. Immutable tags protect versioned images from being
overwritten. Use a new version tag when publishing a changed image.

## 9. Use Podman on Fedora

`docker --version` reported that Docker was not installed. Docker installation was
initially suggested, then superseded when the user confirmed Podman was available.
**No Docker Engine installation is needed for this workflow.**

Verified commands:

```bash
podman --version
podman run --rm docker.io/library/hello-world
```

The reported version was 6.2.0. The image printed “Hello from Docker!”; that is the
image's standard message, even when Podman runs it.

We selected **Debian slim** for training, using `python:3.12-slim`. Alpine uses
musl rather than glibc and does not directly match our prebuilt PyTorch/CUDA Linux
wheels. PyTorch/CUDA dominate image size, so Debian slim is the practical base.

## 10. Prepare and build the Experiment 1 image — completed

Files prepared:

- `deployment/containers/exp1-gpu.Dockerfile`
- `deployment/sagemaker/entrypoint.py`
- `tests/test_sagemaker.py`

The dedicated image sets `DEEPCASE_EXPERIMENT=gnn-exp1`; the generic adapter's default
remains the hybrid. It installs Python 3.12, PyTorch 2.15.0+cu132, PyG, and plotting
dependencies. It accepts `experiment=gnn-exp1` and baseline hyperparameters
`epochs`, `batch-size`, `device`, and optional `limit`.

SageMaker invokes the container with `train`. The adapter reads:

```text
/opt/ml/input/config/hyperparameters.json
/opt/ml/input/data/graphs/graphs.pt
```

It trains in a fresh temporary directory, renders reports, and copies these files
into `/opt/ml/model`, which SageMaker packages as `model.tar.gz`:

```text
model.pt
interpreter.npz
validation.npz
metrics.json
results.md
results.png
results.svg
```

Six adapter tests passed locally, including a synthetic CPU run, report generation,
handling an existing empty model directory, and refusing to overwrite artifacts.
This is not yet validation of the built container or a SageMaker GPU host.

### Build

Run from the DeepCASE-X root after loading `.env`:

```bash
podman build \
  --format docker \
  --platform linux/amd64 \
  -f deployment/containers/exp1-gpu.Dockerfile \
  -t "localhost/deepcase-x:$DEEPCASE_IMAGE_TAG" \
  .
```

The first build downloads substantial PyTorch/CUDA dependencies. It does not train
or upload data. `.dockerignore` excludes local datasets, run outputs, environments,
and secrets from the build context.

### Verify the entry point

```bash
podman run --rm "localhost/deepcase-x:$DEEPCASE_IMAGE_TAG" train --help
```

Expected: `Experiment: gnn-exp1` and options including `--epochs`, `--batch-size`,
and `--device`.

### Verify the packaged runtime

```bash
podman run --rm --entrypoint python \
  "localhost/deepcase-x:$DEEPCASE_IMAGE_TAG" \
  -c 'import torch; print("PyTorch:", torch.__version__); print("CUDA runtime:", torch.version.cuda)'
```

Expected: PyTorch `2.15.0+cu132`, CUDA runtime `13.2`.
These checks do not require local GPU passthrough and do not prove remote GPU
compatibility. The SageMaker smoke job must verify the host driver/runtime pairing.

## 11. Publish the image — completed

Run only after a successful build and the preceding checks. Load `.env` first.
The ECR token goes directly to Podman, not to an environment file or document:

```bash
export AWS_SDK_UA_APP_ID=AWSSkill-SageMaker
aws ecr get-login-password --region "$DEEPCASE_AWS_REGION" |
  podman login --username AWS --password-stdin "$DEEPCASE_ECR_REGISTRY"

podman tag "localhost/deepcase-x:$DEEPCASE_IMAGE_TAG" \
  "$DEEPCASE_ECR_REPOSITORY_URI:$DEEPCASE_IMAGE_TAG"

podman push "$DEEPCASE_ECR_REPOSITORY_URI:$DEEPCASE_IMAGE_TAG"

aws ecr describe-images \
  --repository-name "$DEEPCASE_ECR_REPOSITORY" \
  --image-ids "imageTag=$DEEPCASE_IMAGE_TAG" \
  --region "$DEEPCASE_AWS_REGION" \
  --query 'imageDetails[0].{Digest:imageDigest,SizeBytes:imageSizeInBytes}'
```

Record the returned digest for the training request. These commands upload the
container but do not start a training job. An immutable tag cannot be reused for
a different image; update the version in `.env` for subsequent builds.

## 12. Remaining SageMaker work

Before starting billable training:

1. Confirm the pushed image and its digest.
2. Verify role trust/access, input location, and GPU host CUDA compatibility.
3. Prepare a request selecting the baseline, the `graphs` input channel, one
   configured GPU instance, an output prefix, and a bounded runtime.
4. Review the exact request and run a short smoke job.
5. Inspect that job's CloudWatch logs and downloaded artifacts.
6. Run the full Experiment 1 configuration after the smoke job succeeds.
7. Compare cloud development results with the local report; run later-event
   evaluation separately with frozen weights and threshold.

No endpoint, always-on notebook, or UI hosting is required for this first batch
training milestone. API/UI hosting is a later task.

## References

- [SageMaker execution roles](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-roles.html)
- [SageMaker quotas](https://docs.aws.amazon.com/general/latest/gr/sagemaker.html)
- [Training S3 input region requirements](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_S3DataSource.html)
- [Create an ECR private repository](https://docs.aws.amazon.com/AmazonECR/latest/userguide/repository-create.html)
- [Podman with ECR](https://docs.aws.amazon.com/AmazonECR/latest/userguide/Podman.html)
- [AWS CLI browser login](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sign-in.html)
- [SageMaker training container contract](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-training-algo-dockerfile.html)
- [Podman build options](https://docs.podman.io/en/stable/markdown/podman-build.1.html)
- [PyTorch wheel index](https://download.pytorch.org/whl/torch/)
- [SageMaker pricing](https://aws.amazon.com/sagemaker/ai/pricing/)

## 13. Prepared smoke request

The user confirmed an ECR image of 3354549706 bytes. Its exact digest was saved to
`DEEPCASE_IMAGE_DIGEST` in `.env`. A digest-pinned request was prepared at the
Git-ignored `experiments/runs/aws-smoke/request.json`. Preparation itself did not launch a job; the approved run subsequently completed.

| Setting | Proposed smoke value |
| --- | --- |
| Experiment | `gnn-exp1` |
| Compute | One configured `ml.g5.xlarge`, On-Demand |
| Storage | 30 GiB |
| Epochs | 1 |
| Fit/calibration sample limit | 128 each |
| Batch size | 128 |
| Device | `cuda`, no silent CPU fallback |
| Training runtime limit | 600 seconds |
| Output | Configured jobs prefix plus `exp1-smoke` |

The baseline still scores the full cached development set after the limited
training phase. The runtime limit is not a promise of a ten-minute total wall
clock duration or a fixed charge: provisioning, transfer, and artifact upload are
separate phases. See the AWS pricing link above.

The completed smoke logs confirm GPU execution on an NVIDIA A10G with the
selected image. This validates the CUDA environment for this run.

Before submission, verify role trust, its dataset policy, and graph encryption.
After those checks, review and explicitly approve the billable smoke job. The
prepared request does not submit itself. To generate a future fresh request after
loading `.env` (use a new output filename):

```bash
python deployment/sagemaker/prepare_exp1_smoke.py \
  --output experiments/runs/aws-smoke/request-next.json
```

## 14. Execution-role and input checks — confirmed

The user supplied CLI outputs confirming:

- Trust policy allows `sagemaker.amazonaws.com` to perform `sts:AssumeRole`.
- The inline dataset policy allows bucket location/listing, dataset object reads,
  and output-prefix object reads/writes plus multipart-upload aborts.
- `graphs.pt` has ContentLength 289487501 and ServerSideEncryption `AES256`;
  SSEKMSKeyId is null. This object does not require customer-managed KMS key access.

These checks do not constitute a full audit of organization policies, bucket
policies, caller PassRole permission, or ECR/CloudWatch permissions. No such denial
has been observed. The approved smoke job subsequently completed.

## 15. Smoke job approved and completed

On 2026-12-05 the user explicitly approved the prepared single-instance smoke job.
The request was checked against the approved configuration: one ml.g5.xlarge,
30 GiB volume, one epoch, fit/calibration limit 128, batch size 128, CUDA required,
600-second runtime limit, and the confirmed immutable image digest.

The user submitted the request and reported Completed. The downloaded job
description also confirms completion. Reuse the recorded job name when monitoring
rather than creating another job after an uncertain submission response.


## 16. Download and inspect completed results

From the DeepCASE-X root, load local configuration and download the job referenced
by the saved request:

```bash
set -a
source .env
set +a
export AWS_SDK_UA_APP_ID=AWSSkill-SageMaker
.venv/bin/python deployment/sagemaker/download_exp1_results.py \
  --request experiments/runs/aws-smoke/request.json
```

This describes the existing job, requires Completed, downloads its model archive,
extracts the expected artifacts, and retrieves its CloudWatch logs. It never starts
training. Results go to `experiments/runs/aws-results/<job-name>/`; the downloader
refuses to overwrite an existing destination. If already downloaded, inspect that
folder directly.

Keep `model.tar.gz`, `job-description.json`, and `training.log` as run evidence.
Use `metrics.json`, `results.md`, and the PNG/SVG plots for review.

Observed smoke results:

| Measurement | Value |
| --- | --- |
| Status | Completed |
| GPU | NVIDIA A10G; device cuda |
| Training and billable time reported by SageMaker | 119 seconds each |
| Fit / calibration graphs | 128 / 128 |
| Development examples | 2163 |
| Epochs | 1 |
| Precision / recall / F1 | 25.00% / 8.52% / 12.71% |

This is a pipeline smoke test, not a fully trained model. Do not compare its F1
to the local full experiment as a model-quality comparison. The development
labels are used for threshold selection; these are not independent test metrics.

The original smoke plot clipped its best-epoch annotation. The local plotting
code now positions that annotation relative to the axes and labels smoke plots.
Original downloaded artifacts are preserved. Corrected plots were generated in
`experiments/runs/aws-results/<job-name>/review/`. To regenerate a local review:

```bash
RUN_DIR="experiments/runs/aws-results/$(python -c 'import json; print(json.load(open("experiments/runs/aws-smoke/request.json"))["TrainingJobName"])')"
mkdir -p "$RUN_DIR/review"
cp "$RUN_DIR/metrics.json" "$RUN_DIR/review/metrics.json"
MPLCONFIGDIR=/tmp/deepcase-matplotlib .venv/bin/python \
  -m deepcase_x.baselines.gnn_exp1.plot_results --run "$RUN_DIR/review"
```

The plot fix is local; the existing ECR image retains its original plotting code.
It does not change training or numerical metrics.

## 17. Full Experiment 1 — approved configuration

Proposed configuration: reuse the verified digest-pinned image and graph input,
one On-Demand ml.g5.xlarge, 30 GiB volume, CUDA, batch size 128, up to 30 epochs
with existing early stopping, and no smoke sample limit. Set the training runtime
limit to 1800 seconds and use the configured output prefix plus `exp1-full`.
The runtime limit is not a fixed total wall-clock duration or dollar cap.

Prepare the offline request after loading `.env`:

```bash
.venv/bin/python deployment/sagemaker/prepare_exp1_full.py
```

This writes `experiments/runs/aws-full/request.json` without calling AWS. The user confirmed continuing with full cloud training after reviewing the
local/AWS workflow. The prepared configuration was checked against the successful
smoke request: image, role, and input match. The downloaded job description now confirms successful completion (section 19).


## 18. Submit and monitor the full run

The request already exists; do not regenerate it for this submission. From the
repository root, load configuration and submit once:

```bash
set -a
source .env
set +a
export AWS_SDK_UA_APP_ID=AWSSkill-SageMaker
JOB_NAME=$(python -c 'import json; print(json.load(open("experiments/runs/aws-full/request.json"))["TrainingJobName"])')
aws sagemaker create-training-job \
  --cli-input-json file://experiments/runs/aws-full/request.json \
  --region "$DEEPCASE_AWS_REGION" \
  --no-cli-pager
```

This starts billable training. If submission times out or reports that the name
already exists, check this same job before attempting any new submission:

```bash
aws sagemaker describe-training-job \
  --training-job-name "$JOB_NAME" \
  --region "$DEEPCASE_AWS_REGION" \
  --query '{Status:TrainingJobStatus,Stage:SecondaryStatus,Failure:FailureReason}' \
  --output json --no-cli-pager
```

Follow its logs (Ctrl+C stops following logs, not training):

```bash
aws logs tail /aws/sagemaker/TrainingJobs \
  --log-stream-name-prefix "$JOB_NAME/" \
  --since 30m --follow --region "$DEEPCASE_AWS_REGION"
```

Logs may not appear until the training container starts. When status is Completed:

```bash
.venv/bin/python deployment/sagemaker/download_exp1_results.py \
  --request experiments/runs/aws-full/request.json
```

Review metrics before selecting this model for the deployed API. API and web
hosting are subsequent steps; the training job itself does not deploy either.


## 19. Full training results and application handoff

The downloaded full job description reports Completed, with 193 training seconds
and 193 billable seconds. Logs confirm NVIDIA A10G CUDA execution and 45,000 fit,
5,000 calibration, and 2,163 development samples. Metrics record nine epochs run
and the selected checkpoint at epoch six.

| Development metric | Value |
| --- | --- |
| Precision | 88.10% |
| Recall | 94.60% |
| F1 | 91.23% |
| True positives / false positives | 333 / 45 |
| False negatives / true negatives | 19 / 1766 |

These development scores use a threshold selected on development labels; they
are not independent held-out test results. The full archive and seven expected
artifacts are present under `experiments/runs/aws-results/<full-job-name>/`.

Before deploying the existing application, account for its actual contract:

- The current API reads saved CSV/JSON outputs. It does not load model weights
  or predict on incoming requests.
- Baseline routes require `predictions.csv`, produced by the frozen-model
  evaluation workflow. This CSV is not among the seven training artifacts.
- The UI initially opens hybrid interpreter clusters. Those require a separate
  hybrid model and review stage; the Experiment 1 baseline does not produce them.
- `/api/ready` currently checks hybrid artifacts. A baseline-only deployment
  would need readiness and UI configuration changes.

The user selected Experiment 1 training results for the first deployment. The
separate future prediction and SOC tagging section is documented in
[application workflow](application-workflow.md). No API/web infrastructure has
been provisioned in this step.


## 20. Experiment 1 training results API and web view

The results view now reads the downloaded training artifacts directly. It does
not require later-event `predictions.csv` or hybrid clusters. Configure
`DEEPCASE_REVIEW_MODE=exp1` and `DEEPCASE_TRAINING_DIR` to the downloaded full run.
See [local launch commands](application-workflow.md#run-locally-with-the-downloaded-aws-results).

The screen shows run provenance, precision/recall/F1, the development confusion
matrix, threshold, loss history, saved plot, and selected checkpoint. It explicitly
identifies development threshold tuning and smoke runs. AWS job descriptions
are reduced to selected status/timing fields before API responses.

Validation: seven API tests passed, production TypeScript/Vite build passed,
and the actual downloaded full run was loaded successfully by the API reader.
Browser interaction has not yet been manually verified. API/web cloud hosting
remains the next deployment step.


## 21. Single EC2 test server selected

The user selected one EC2 server for the results API and web UI. A combined
CPU-only review image was built and tested against the full SageMaker artifacts.
It serves HTML, readiness, metrics, and PNG from the same container.

The EC2 CloudFormation template passed AWS ValidateTemplate. The default VPC,
subnet, and internet-gateway route were inspected in the configured region.
The proposal is one t3.small, 20 GiB encrypted gp3, no inbound ports, and browser
access through a Session Manager tunnel. A public IPv4 provides outbound access;
this is not a publicly accessible application. Unlike training, EC2 must be
stopped after testing to stop compute billing.

See [EC2 deployment steps](../deployment/ec2/README.md) for image/artifact upload,
launch review, connection, and stop/resume commands. The Session Manager plugin
is not installed locally yet. No EC2 server has been created; the next user
step is publishing the prepared image and display files.


## 22. Reuse the original SageMaker output

The user confirmed the review image digest; it was saved separately in `.env`.
The duplicate display-file upload step is superseded: EC2 will download the
existing completed training archive from S3. Bootstrap checks the job status and
archive URI, extracts only metrics/PNG, and writes sanitized job metadata locally.
The role is scoped to that archive and training job.

The updated request is `experiments/runs/ec2-review/parameters-existing-run.json`.
See the [EC2 guide](../deployment/ec2/README.md) for launch and connection steps.
No container rebuild is required: only the host bootstrap and infrastructure
configuration changed. The instance is not yet launched.


## 23. EC2 stack completed — connect the browser

The user supplied CloudFormation CREATE_COMPLETE and its InstanceId output.
This stack requires a bootstrap readiness signal, so successful creation also
confirms the application passed its startup readiness check. Browser access has
not yet been verified. Retrieve the instance ID from stack outputs; do not commit
account-specific instance identifiers into shared documentation.

The local Session Manager plugin was still absent when checked. On this x86_64
Fedora workstation, use the AWS RPM via dnf:

```bash
sudo dnf install -y https://s3.amazonaws.com/session-manager-downloads/plugin/latest/linux_64bit/session-manager-plugin.rpm
session-manager-plugin --version
```

Then use the [EC2 guide's connection commands](../deployment/ec2/README.md#4-open-the-application)
and open http://localhost:8080 while the tunnel remains running. Closing the
tunnel does not stop EC2; stop the test instance separately when finished.

## 24. Event connections prepared locally

The Experiment 1 events/graphs tab now reads a derived export of all 2,163
saved development decisions and their cached causal graphs. Counts match the
full SageMaker report, including 333 true positives. No training was rerun.
Eight API tests, the web production build, and real-artifact endpoint checks
passed. See [event explorer details](application-workflow.md#experiment-1-event-and-graph-explorer-2026-12-10).

The deployed EC2 application is unchanged. Cluster-method selection is pending
before preparing a combined cloud rollout; the original training archive lacks
the newly generated event-review.json artifact.

## 25. Exploratory embedding clusters prepared

The user chose grouping the existing baseline embeddings. No training was rerun.
The derived analysis found 10 clusters with 157 unclustered events from the 2,163
development examples. Alert decisions remain unchanged. The UI and API expose
cluster members and linked causal event graphs, with provenance validation.

The v2 review container was built and checked using the real exported data.
See [cluster rollout steps](../deployment/ec2/cluster-rollout.md). AWS credentials
expired during read-only deployment checks, so no image upload, stack update,
or server rollout was performed in this step.


## 26. Cluster explorer deployed and verified (2026-12-10)

After AWS sign-in was refreshed, the v2 review image and two analysis files were
published. A CloudFormation change set confirmed only one IAM policy addition;
EC2 was not replaced or reconfigured. The stack update and SSM container rollout
completed successfully. A stopped previous container is retained for rollback.

Live API checks confirmed 2,163 events, ten clusters, 157 unclustered events,
unchanged training F1, and a sample causal graph with 12 nodes and 29 historical
edges. Refresh the existing browser tunnel and select Exploratory clusters.
See the [rollout record](../deployment/ec2/cluster-rollout.md).


## 27. Budget controls and compute shutdown (2026-12-10)

The user has a $116 six-month testing budget and asked to preserve S3. Inventory
found the review EC2 server running and a separate data-analysis notebook in
service. The user confirmed leaving the notebook stopped until needed. Both
resources are now verified stopped; saved disks and S3 were retained. No active
DeepCASE-named training/processing jobs or endpoints were found in this region.

The [start/stop and budget guide](aws-start-stop-and-budget.md) contains separate
commands for the server, private browser tunnel, notebook, and optional active-job
cancellations. It explains residual EBS, notebook disk, ECR, S3, and log costs.
The lifecycle helper passed four safety tests.

A password-protected temporary Cloudflare link was prepared locally but automatic
approval review blocked its execution pending explicit authorization to relay
private event/training data through Cloudflare. No public link or scheduled
auto-stop was created. The EC2 server was stopped normally instead.


## 28. Authorized temporary presentation link (2026-12-10)

The user explicitly authorized relaying DeepCASE event/training data through
Cloudflare. EC2 was restarted; the analysis notebook remains stopped. The host
now runs a loopback-only Nginx authentication proxy and a transient Quick Tunnel.
The password stays in the local ignored `.env`; only its hash was sent to EC2.
No inbound security-group ports were added and S3 was not modified.

Verification through the public HTTPS URL rejected anonymous UI/API access and
wrong credentials with 401. Correct credentials loaded HTML, JavaScript, and
2,163 events / ten clusters. EC2 shutdown is scheduled for 10:16 a.m. Costa Rica
time on 2026-12-10. The transient proxy/tunnel also have runtime limits.

The [start/stop and budget guide](aws-start-stop-and-budget.md) documents bounded
demo sessions, early shutdown, and independent notebook control. The expiring
URL and verification evidence are under the ignored experiments/runs directory.
