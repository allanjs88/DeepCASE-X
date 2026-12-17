# DeepCASE-X on EC2 CPU

## Proposal for Cargill

Use a temporary CPU instance in Ohio to demonstrate that Experiment 1 can
train a GRU + GraphSAGE model on EC2, validate it and save results in S3.
The account stays on the AWS Free plan. The run consumes AWS credits.
The [GPU proposal](gpu-proposal.md) remains a separate option for CUDA benchmarking.

| Component | CPU configuration |
| --- | --- |
| Compute | One m7i-flex.large, 2 vCPUs, 8 GiB RAM, Amazon Linux 2023 |
| Storage | 30 GiB encrypted gp3 root volume deleted on termination |
| Inputs | Existing S3 graph cache and digest-pinned ECR Experiment 1 image |
| Smoke test | One epoch, batch size 128, 128 fit and 128 calibration examples |
| Full training | Batch size 128, up to 30 epochs, early stopping after three epochs without improvement in calibration loss |
| Outputs | KMS-encrypted S3 archive and a completion record with SHA-256 |
| Access | No inbound ports. The host downloads inputs and the container runs offline. |

## Full CPU training · December 16, 2026

Run `ec2-exp1-full-1187954f88a9` used 45,000 training examples, 5,000
calibration examples and 2,163 development examples. Early stopping selected
epoch 10 after 13 epochs. The container ran for 325 seconds, excluding
provisioning, image download, S3 transfer and shutdown. The archive passed
SHA-256 verification. Saved predictions reproduced the confusion matrix.

| Development measure | EC2 CPU | Earlier SageMaker A10G |
| --- | ---: | ---: |
| Precision | 92.92% | 88.10% |
| Recall | 93.18% | 94.60% |
| F1 | 93.05% | 91.23% |
| False positives | 25 | 45 |
| False negatives | 24 | 19 |
| Selected epoch | 10 | 6 |

The CPU run produced 20 fewer false positives and missed five more events.
Both runs used development labels to select a threshold. Independent test
performance remains unmeasured. Different checkpoints and a single run per
device limit conclusions about hardware. See the [SageMaker results](../../docs/sagemaker-setup-walkthrough.md#19-full-training-results-and-application-handoff).

Local files for the presentation are under `experiments/runs/ohio-cpu-full-1216/`.
The S3 archive and completion record remain in the run-specific output prefix.

## Verified Ohio rehearsal · December 16, 2026

Run `ec2-exp1-smoke-9c4777455174` completed on the AWS Free plan.
The training container ran for **33 seconds**. This excludes provisioning,
image download, upload and shutdown. The S3 archive passed SHA-256 verification
and contained model weights, interpreter data, validation predictions,
metrics and plots. The local CPU run produced the same confusion matrix.

| Validation measure | Result |
| --- | ---: |
| Events | 2,163 |
| Precision | 67.05% |
| Recall | 50.28% |
| F1 | 57.47% |
| True positives / false positives | 177 / 87 |
| False negatives / true negatives | 175 / 1,724 |

The downloaded files are under `experiments/runs/ohio-cpu-1216/` on the
presentation machine. They are excluded from version control.

## Presentation

Show the EC2 run ID, the CPU device in metrics.json and the saved results.png.
Explain that the small sample tests the training and artifact pipeline. Use
a full run for model quality comparisons. The existing review dashboard
requires a full run and stays unchanged during this rehearsal.

## Repeat in Ohio

Run in Bash from DeepCASE-X with the project .env loaded by the commands
below. Check the remaining credits before launching. The training image
includes CUDA libraries. Choose `mode=full` for full training or `mode=smoke`
for the rehearsal. The same generator supports both CPU and GPU. Keep
`--cpu` for the Free plan. Only the training stack is launched here.

```bash
set -e
set -a
source .env
set +a
export AWS_REGION=us-east-2 AWS_DEFAULT_REGION=us-east-2
test "$(aws sts get-caller-identity --query Account --output text)" = "$DEEPCASE_AWS_ACCOUNT_ID"
aws freetier get-account-plan-state --region us-east-1 --query '[accountPlanType,accountPlanRemainingCredits]'
test "$(aws ec2 describe-instance-types --instance-types m7i-flex.large --query 'InstanceTypes[0].FreeTierEligible' --output text)" = True
mode=full
d="experiments/runs/ohio-cpu-$mode-$(date +%s)"
.venv/bin/python deployment/ec2/prepare_gpu.py "$mode" "$d" --cpu
run=$(jq -r '.[]|select(.ParameterKey=="TrainingJobName").ParameterValue' "$d/train-params.json")
key=$(jq -r '.[]|select(.ParameterKey=="ArtifactsKey").ParameterValue' "$d/train-params.json")
stack="$run-train"
echo "$stack"
```

Launch once. Save the stack name for cleanup even if a later step fails.

```bash
aws cloudformation create-stack --stack-name "$stack" --template-body "file://$d/train.json" \
  --parameters "file://$d/train-params.json" --capabilities CAPABILITY_IAM --on-failure DELETE --timeout-in-minutes 12
aws cloudformation wait stack-create-complete --stack-name "$stack"
id=$(aws cloudformation describe-stacks --stack-name "$stack" --query 'Stacks[0].Outputs[0].OutputValue' --output text)
for attempt in {1..4}; do
    aws ec2 wait instance-stopped --instance-ids "$id" && break
done
url="s3://$DEEPCASE_S3_BUCKET/$key"
aws s3 cp "$url.json" "$d/job.json"
aws s3 cp "$url" "$d/model.tar.gz"
jq -e --arg mode "$mode" --arg run "$run" '.TrainingJobName==$run and .TrainingJobStatus=="Completed" and .Mode==$mode' "$d/job.json"
echo "$(jq -r .SHA256 "$d/job.json")  $d/model.tar.gz" | sha256sum -c -
tar xOf "$d/model.tar.gz" ./metrics.json > "$d/metrics.json"
jq -e --arg mode "$mode" '.device=="cpu" and .smoke_run==($mode=="smoke") and (.history|length)>0' "$d/metrics.json"
tar xOf "$d/model.tar.gz" ./results.png > "$d/results.png"
```

The host schedules shutdown after 45 minutes when bootstrap starts and
powers off on exit. If a waiter times out, check EC2 and the instance console.
After success or a failed run, delete only this temporary stack. S3 results
remain available. Stopped EBS volumes consume credits until deleted.

```bash
aws cloudformation delete-stack --stack-name "$stack"
aws cloudformation wait stack-delete-complete --stack-name "$stack"
```
