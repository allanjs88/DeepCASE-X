# DeepCASE-X on EC2

## Proposal for Cargill

Run Experiment 1 on a temporary EC2 g5.xlarge in Ohio. Reuse the existing
CUDA training image and graph dataset. Keep results in S3 so the GPU can
shut down before the presentation. A separate t3.small serves the FastAPI
and React application through a private Session Manager tunnel.

```mermaid
flowchart LR
    S3[(S3 graphs.pt)] --> GPU[EC2 g5.xlarge training]
    ECR[ECR pinned images] --> GPU
    GPU --> Results[(S3 archive and completion record)]
    Results --> CPU[EC2 t3.small review]
    ECR --> CPU
    CPU --> SSM[Session Manager] --> Browser
```

The historical SageMaker baseline reached 91.23% development F1 in 193
billable seconds. Show the new EC2 run ID, CUDA device, epoch curves and
development F1 separately. This comparison covers the GNN baseline only.
Hybrid training, clustering and the analysis notebook remain separate.

At the illustrative $1.006/hour EC2 rate, 10 minutes costs about $0.17.
The prior $1.408/hour SageMaker estimate implies about $0.075 per baseline
run. EC2 must finish within roughly 270 total running seconds to beat that
estimate for one job. Record launch-to-stop time including image download
and upload. Compare actual regional charges including EBS, IPv4 and review
time before claiming savings. The six-month project budget is $116.

## Rehearsal

Use Bash from DeepCASE-X. Run one section at a time. Launches incur charges.
Use the project AWS account and confirm Ohio, a public subnet with G5
capacity, at least four available On-Demand G-family vCPUs, and permission
to pass the generated instance role and use the project KMS key.
The S3 graph prefix must contain graphs.pt. The existing training digest
must point to the Experiment 1 GPU image. Use an unused output directory
per attempt. Keep the previous review stack untouched.

```bash
aws login
set -a
source .env
set +a
export AWS_DEFAULT_REGION="$DEEPCASE_AWS_REGION"
aws sts get-caller-identity
aws ssm get-parameter --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-amazon-linux-2023/latest/ami-id --query Parameter.Value
aws ec2 describe-instance-type-offerings --location-type availability-zone --filters Name=instance-type,Values=g5.xlarge
aws ec2 describe-subnets --subnet-ids "$DEEPCASE_REVIEW_SUBNET_ID" --query 'Subnets[].AvailabilityZone'
aws s3 ls "${DEEPCASE_S3_GRAPHS_URI%/}/graphs.pt"
```

The Ohio launch on 2026-12-16 failed because the Free account plan excluded
g5.xlarge even after AWS approved the four-vCPU quota. The launch helper
below checks the plan before creating resources. Changing plans is a
separate billing decision.

Define these helpers once. Stack creation alone does not prove training
succeeded. A completion record is written last. The GPU host requests
shutdown on exit and schedules a 45-minute shutdown when user data starts.
If bootstrap never starts, stop the instance manually. Monitor it in EC2.
Stopped volumes still cost money.

```bash
prepare_run() {
    dir="experiments/runs/ec2-$1-$(date +%s)"
    .venv/bin/python deployment/ec2/prepare_gpu.py "$1" "$dir" || return 1
    run=$(jq -r '.[]|select(.ParameterKey=="TrainingJobName").ParameterValue' "$dir/train-params.json")
    key=$(jq -r '.[]|select(.ParameterKey=="ArtifactsKey").ParameterValue' "$dir/train-params.json")
    echo "$run"
}
launch_stack() {
    if [[ "$1" == train ]]; then
        local plan
        plan=$(aws freetier get-account-plan-state --region us-east-1 --query accountPlanType --output text) || return 1
        if [[ "$plan" == FREE ]]; then
            echo "The AWS Free account plan excludes g5.xlarge." >&2
            return 1
        fi
    fi
    aws cloudformation validate-template --template-body "file://$dir/$1.json" >/dev/null &&
    aws cloudformation create-stack --stack-name "$run-$1" --capabilities CAPABILITY_IAM \
      --template-body "file://$dir/$1.json" --parameters "file://$dir/$1-params.json" &&
    aws cloudformation wait stack-create-complete --stack-name "$run-$1"
}
instance_id() {
    aws cloudformation describe-stacks --stack-name "$run-$1" \
      --query 'Stacks[0].Outputs[?OutputKey==`InstanceId`].OutputValue | [0]' --output text
}
check_training() {
    gpu=$(instance_id train) || return 1
    aws ec2 wait instance-stopped --instance-ids "$gpu" || return 1
    aws s3 cp "s3://$DEEPCASE_S3_BUCKET/$key.json" "$dir/job.json" &&
    jq -e --arg run "$run" '.TrainingJobName==$run and .TrainingJobStatus=="Completed"' "$dir/job.json"
}
```

Run the one-epoch smoke test first. If the waiter times out, inspect EC2
and retry check_training. For failures inspect the instance console output
and /var/log/cloud-init-output.log. Do not proceed without a successful record.
Delete only the disposable training stack after checking results.

```bash
prepare_run smoke && launch_stack train && check_training &&
  aws cloudformation delete-stack --stack-name "$run-train"
```

Build and publish a fresh review image for the EC2 source label. Keep the
digest override in this shell. The existing .env remains unchanged.

```bash
tag="ec2-review-$(date +%s)"
image="$DEEPCASE_ECR_REPOSITORY_URI:$tag"
aws ecr get-login-password | podman login --username AWS --password-stdin "$DEEPCASE_ECR_REGISTRY"
podman build -f deployment/containers/review.Dockerfile -t "$image" . &&
  podman push --digestfile /tmp/"$tag.digest" "$image" &&
  export DEEPCASE_REVIEW_IMAGE_DIGEST="$(cat /tmp/"$tag.digest")"
```

Run the full 30-epoch configuration. The review server verifies the run ID,
mode and archive checksum and extracts only display files. Keep this shell open.

```bash
prepare_run full && launch_stack train && check_training &&
  aws cloudformation delete-stack --stack-name "$run-train" &&
  launch_stack review
```

## Present and close

With the Session Manager plugin installed, start the tunnel and open
http://127.0.0.1:8000. Confirm /api/ready succeeds and /api/training shows
EC2 and the expected run ID. Show that the GPU is stopped or terminated.

```bash
aws ssm start-session --target "$(instance_id review)" \
  --document-name AWS-StartPortForwardingSession \
  --parameters '{"portNumber":["8000"],"localPortNumber":["8000"]}'
```

After the demo, end the tunnel with Ctrl+C. Delete the temporary review
stack when no longer needed. S3 results and ECR images remain.

```bash
aws cloudformation delete-stack --stack-name "$run-review"
aws cloudformation wait stack-delete-complete --stack-name "$run-review"
```

References include the [AWS GPU guide](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/configure-gpu-instances.html)
and [AWS Deep Learning Base GPU AMI](https://docs.aws.amazon.com/dlami/latest/devguide/aws-deep-learning-x86-base-gpu-ami-amazon-linux-2023.html).
