# SageMaker AI batch workflow

This implementation separates CPU preprocessing, CPU/GPU model training, and
review clustering. The request generator writes JSON locally and never contacts AWS.
No AWS resources have been provisioned by the migration.

## Container

From the repository root, with Docker available:

```bash
docker build -f deployment/containers/ml.Dockerfile -t deepcase-x-ml .
docker build -f deployment/containers/api.Dockerfile -t deepcase-x-api .
```

The model image installs the validated Python 3.12 CPU dependencies and GCC for
raw-log extraction. `requirements/constraints-python312-cpu.txt` records the
validated dependency versions. The API image installs only its own dependencies.
Docker builds have not been run in the migration environment because Docker is
not installed. Validate the image before pushing it to your ECR repository.

The ML entry point accepts `train`, `preprocess`, or `cluster`. Local CLI smoke
commands work in the container with input/output volumes mounted at your chosen
paths. SageMaker adds `train` for training jobs. The adapter reads native
`/opt/ml/input/config/hyperparameters.json`, the `graphs` channel at
`/opt/ml/input/data/graphs`, and writes model artifacts to `/opt/ml/model`.

A Processing clustering job consumes the training `model.tar.gz`; the adapter
reads only its regular `model.pt` member into a temporary directory. The new
checkpoint embeds training metadata, including smoke status. Inference endpoints
and online event-history management are outside this first batch implementation.

## GPU image

Use `deployment/containers/ml-gpu.Dockerfile` for CUDA 13.2/PyTorch 2.15.0:

```bash
docker build -f deployment/containers/ml-gpu.Dockerfile -t deepcase-x-ml-gpu .
```

Set `device` to `cuda` in the configuration's `training` and `clustering` sections,
and select a GPU instance supported by your AWS region and quota. `auto` uses CUDA
when available; `cuda` fails explicitly if it is unavailable. The GPU image needs a
compatible host NVIDIA driver and GPU container runtime. This image has not yet
been built or executed on SageMaker. The existing `ml.Dockerfile` is the CPU option.
Graph preprocessing, DBSCAN, and nearest-neighbor searches remain CPU operations.
The request generator currently uses the same image/instance for all stages;
edit the preprocessing request to use a CPU image/instance to avoid idle GPU cost.

## Prepare storage and requests

Supply a private S3 raw prefix containing `auth.txt` and `redteam.txt`, and a
metadata prefix containing `vocabulary.json` and `predictions_matched.csv`. Each
file must be directly under its corresponding prefix. Use a private output prefix
and the ECR image URI from a successful image build/push. Select an execution role
with access to those resources. Raw inputs can be much larger than prepared graph
caches: size the job volume and instance RAM for the actual data.

The following is an example using placeholder account resources. Instance choice,
region, quota, and storage size must be selected for your AWS account.

```bash
python deployment/sagemaker/requests.py \
  --name deepcase-x-001 \
  --role 'arn:aws:iam::123456789012:role/DeepCaseSageMakerExecution' \
  --image '123456789012.dkr.ecr.us-east-1.amazonaws.com/deepcase-x:validated' \
  --prefix 's3://YOUR-BUCKET/deepcase/jobs' \
  --raw 's3://YOUR-BUCKET/deepcase/data/lanl/raw/' \
  --metadata 's3://YOUR-BUCKET/deepcase/data/lanl/metadata/' \
  --instance ml.m5.xlarge --volume 100 \
  --config experiments/configs/lanl.json \
  --output experiments/runs/aws-requests-001
```

Review the three request files. They use one instance per stage; select a GPU instance and GPU image for CUDA. This code
does not implement distributed training or sharded clustering.

## Submit stages in order

These commands create billable jobs. They are instructions for the deployment
step, not actions performed by request generation. Configure your AWS CLI region
and credentials first. Do not submit the next stage until the previous one reports
`Completed`; inspect failure reasons and CloudWatch logs otherwise.

```bash
aws sagemaker create-processing-job \
  --cli-input-json file://experiments/runs/aws-requests-001/preprocess.json
aws sagemaker describe-processing-job \
  --processing-job-name deepcase-x-001-preprocess \
  --query ProcessingJobStatus

# After preprocessing reports Completed:
aws sagemaker create-training-job \
  --cli-input-json file://experiments/runs/aws-requests-001/train.json
aws sagemaker describe-training-job \
  --training-job-name deepcase-x-001-train \
  --query TrainingJobStatus

# After training reports Completed:
aws sagemaker create-processing-job \
  --cli-input-json file://experiments/runs/aws-requests-001/cluster.json
aws sagemaker describe-processing-job \
  --processing-job-name deepcase-x-001-cluster \
  --query ProcessingJobStatus
```

For `--prefix s3://YOUR-BUCKET/deepcase/jobs` and `--name deepcase-x-001`, artifacts
are wired as follows:

| Stage | S3 artifact path under that prefix |
| --- | --- |
| Preprocessing | `deepcase-x-001/processed/cache/graphs.pt` |
| Training | `deepcase-x-001/training/deepcase-x-001-train/output/model.tar.gz` |
| Review | `deepcase-x-001/review/clusters.json`, `clusters.csv`, `graph_views.json`, etc. |

To reuse a prepared cache, place its compatible artifacts at the generated
training input prefix and start at training. To reuse a trained model, provide its
archive at the clustering request's model URI and the matching cache at its graph
URI. Model and cache vocabularies must match.

This is a sequential job workflow, not yet a managed SageMaker Pipelines resource.
It deliberately exposes the request JSON for review before account deployment.

## Serve completed results

After clustering reports `Completed`, synchronize its review prefix to a fresh
local artifact directory. Check its `COMPLETE` marker, then start the API with
`DEEPCASE_CLUSTERS_DIR` pointing there. The API container can read a read-only mount
at `/artifacts/hybrid`. The optional baseline mount is `/artifacts/baseline/evaluation`.
The UI's production host must route `/api/*` to this service. An authenticated
application ingress and automated artifact synchronization remain deployment work.

## AWS references

- [Training container input configuration](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-training-algo-running-container.html)
- [Training output directories](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-training-algo-output.html)
- [Processing entry point and arguments](https://docs.aws.amazon.com/sagemaker/latest/dg/byoc-run-image.html)
- [Processing S3 inputs and outputs](https://docs.aws.amazon.com/sagemaker/latest/dg/byoc-input-and-output.html)
