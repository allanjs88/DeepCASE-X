# DeepCASE-X: SageMaker AI setup walkthrough

Last updated: 2026-12-05. This records the work completed together and the next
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
| SageMaker GPU smoke job | Pending |
| Full SageMaker experiment | Pending |

The image is uploaded; no SageMaker training job has been submitted yet.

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

## 13. Current step: review the prepared smoke request

The user confirmed an ECR image of 3354549706 bytes. Its exact digest was saved to
`DEEPCASE_IMAGE_DIGEST` in `.env`. A digest-pinned request was prepared at the
Git-ignored `experiments/runs/aws-smoke/request.json`. No AWS job was launched.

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

The image imports successfully locally, but the managed training host's driver
compatibility with CUDA 13.2 remains unverified. GPU execution is a smoke-test
acceptance condition; inspect failures rather than silently switching to CPU.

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
has been observed. The prepared job remains unsubmitted, awaiting approval for
one billable On-Demand smoke job with a 600-second training runtime limit.

## 15. Smoke job approved — submission pending

On 2026-12-05 the user explicitly approved the prepared single-instance smoke job.
The request was checked against the approved configuration: one ml.g5.xlarge,
30 GiB volume, one epoch, fit/calibration limit 128, batch size 128, CUDA required,
600-second runtime limit, and the confirmed immutable image digest.

The user will submit the existing request once from their terminal. Approval is
recorded; it is not evidence of submission or job completion. Reuse the recorded
job name when monitoring rather than creating another job after an uncertain
submission response.
