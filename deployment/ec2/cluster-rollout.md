# Add exploratory clusters to the existing review server

## Deployment completed: 2026-12-10

The v2 image and two versioned analysis files were published. AWS validated the
CloudFormation template; the inspected change set added only AnalysisPolicy,
with no modifications to existing resources. The stack reached UPDATE_COMPLETE.
The SSM rollout succeeded after checking a candidate before switching port 8000.
The previous stopped container remains available for rollback.

Live verification returned 2,163 events, 10 clusters, and 157 unclustered events.
A selected event graph returned 12 nodes and 29 historical edges. The true-positive
count remains 333 and development F1 remains 0.9123287671232877. The root web page
and cluster/member/graph endpoints responded successfully. Manual browser visual
inspection has not been performed by the agent.

Refresh the existing browser tunnel at http://localhost:8080 and select
**Exploratory clusters**. Original model/training artifacts remain unchanged.
Deployment and verification evidence is saved under the ignored
`experiments/runs/ec2-review/cluster-rollout/` directory. The commands below are
reproduction instructions; do not rerun the immutable image push or the same
request preparation simply to open the UI.


## Prepared locally

The user chose DBSCAN analysis of the frozen Experiment 1 embeddings, not the
separate hybrid model. No network training, threshold tuning, or refitting of
normalization occurred. Existing training metrics and alert decisions are intact.

The analysis generated 10 clusters and 157 noise/small-category events from all
2,163 development events. DBSCAN runs separately for each observed category,
using saved training-reference normalization and Euclidean distance. Minimum
samples is 5, including self. Each category's radius is the 90th percentile of
its fifth-neighbor distance, with a numerical floor of 0.000001. Categories with
fewer than five events remain unclustered. This is an exploratory heuristic,
not a validated security classification. Red Team labels and model alerts are
shown only after membership is determined. Cluster IDs are analysis-local.

Two new derived files accompany the original completed training run:

- `event-review.json`: saved decisions joined to exact cached model-input graphs.
- `embedding-clusters.json`: assignments, method parameters, and provenance hashes.

These were not in the original SageMaker archive. Publish only these additional
analysis files; do not replace or re-upload the model archive. Both files must
remain paired: cluster provenance includes the event export's SHA-256 digest.
The current exports were computed locally using the AWS-trained checkpoint.
A future SageMaker processing stage can run the same analysis code on AWS.

The `localhost/deepcase-x-review:exp1-v2` image is built and passed container
checks against these files. Eight API tests, actual-data checks, category/noise
checks, and the production web build passed. Browser usability still needs
manual verification. The EC2 service has now been updated; see the completion record above.

## Publish when AWS authentication has been refreshed

Load `.env` from the repository root. It now has a separate next image tag and
versioned analysis prefix. Keep the existing deployed image digest unchanged.

```bash
set -a
source .env
set +a
export AWS_SDK_UA_APP_ID=AWSSkill-SageMaker
aws ecr get-login-password --region "$DEEPCASE_AWS_REGION" |
  podman login --username AWS --password-stdin "$DEEPCASE_ECR_REGISTRY"
podman tag localhost/deepcase-x-review:exp1-v2 \
  "$DEEPCASE_ECR_REPOSITORY_URI:$DEEPCASE_REVIEW_NEXT_IMAGE_TAG"
podman push "$DEEPCASE_ECR_REPOSITORY_URI:$DEEPCASE_REVIEW_NEXT_IMAGE_TAG"
for artifact in event-review.json embedding-clusters.json; do
  aws s3 cp "experiments/runs/aws-results/$DEEPCASE_REVIEW_RUN/$artifact" \
    "s3://$DEEPCASE_S3_BUCKET/$DEEPCASE_REVIEW_ANALYSIS_PREFIX/$artifact" \
    --sse AES256 --region "$DEEPCASE_AWS_REGION" --no-progress
done
aws ecr describe-images --repository-name "$DEEPCASE_ECR_REPOSITORY" \
  --image-ids "imageTag=$DEEPCASE_REVIEW_NEXT_IMAGE_TAG" \
  --query 'imageDetails[0].imageDigest' --output text \
  --region "$DEEPCASE_AWS_REGION" --no-cli-pager
```

Save that digest as `DEEPCASE_REVIEW_NEXT_IMAGE_DIGEST` in `.env` and reload it.
The new analysis objects explicitly use S3-managed encryption; the original model
archive retains its existing KMS encryption and permission. No public ACL is set.

## Check the existing stack and prepare the update

```bash
aws cloudformation get-template --stack-name "$DEEPCASE_REVIEW_STACK" \
  --template-stage Original --query TemplateBody --output json \
  --region "$DEEPCASE_AWS_REGION" --no-cli-pager \
  > experiments/runs/ec2-review/deployed-template.json
INSTANCE_ID=$(aws cloudformation describe-stacks --stack-name "$DEEPCASE_REVIEW_STACK" \
  --query 'Stacks[0].Outputs[?OutputKey==`InstanceId`].OutputValue | [0]' \
  --output text --region "$DEEPCASE_AWS_REGION")
.venv/bin/python deployment/ec2/prepare_cluster_rollout.py \
  --instance "$INSTANCE_ID" \
  --deployed-template experiments/runs/ec2-review/deployed-template.json
aws cloudformation validate-template \
  --template-body file://deployment/ec2/review-stack.json \
  --region "$DEEPCASE_AWS_REGION" --no-cli-pager
```

Stop if any command fails. The preparation script checks that all existing
resources match the proposed template before writing requests. The intended
stack change adds only read permission for the two analysis files; EC2 and its
bootstrap stay unchanged. Live comparison/validation initially required refreshed credentials; both
subsequently passed before the recorded deployment.

```bash
aws cloudformation update-stack --stack-name "$DEEPCASE_REVIEW_STACK" \
  --template-body file://deployment/ec2/review-stack.json \
  --parameters file://experiments/runs/ec2-review/cluster-rollout/stack-parameters.json \
  --capabilities CAPABILITY_IAM --region "$DEEPCASE_AWS_REGION" --no-cli-pager
aws cloudformation describe-stacks --stack-name "$DEEPCASE_REVIEW_STACK" \
  --query 'Stacks[0].StackStatus' --region "$DEEPCASE_AWS_REGION" --no-cli-pager
```

Wait for UPDATE_COMPLETE before sending the application rollout:

```bash
aws ssm send-command \
  --cli-input-json file://experiments/runs/ec2-review/cluster-rollout/ssm-command.json \
  --query 'Command.CommandId' --output text \
  --region "$DEEPCASE_AWS_REGION" --no-cli-pager
```

Use the returned ID as `COMMAND_ID` to inspect completion:

```bash
aws ssm get-command-invocation --command-id "$COMMAND_ID" \
  --instance-id "$INSTANCE_ID" --region "$DEEPCASE_AWS_REGION" \
  --query '{Status:Status,Output:StandardOutputContent,Error:StandardErrorContent}' \
  --no-cli-pager
```

The script creates a fresh mounted release, downloads the two files, and tests
the digest-pinned candidate on host loopback port 8001. Only after it serves the
cluster/event APIs and UI does the script replace port 8000's container. There is
a brief interruption. It restores the previous container if the new one fails
checks after switching. A stopped previous container remains for recovery.
The restart policy preserves the updated service on reboot. Recreating the EC2
instance still uses the original bootstrap image; rerun this rollout after any
instance replacement. The rollback path is implemented but not yet exercised on
EC2. The stack update and SSM rollout subsequently completed successfully as recorded above.

Reconnect the existing SSM browser tunnel and refresh. Select **Exploratory
clusters**, then a cluster, then an event to inspect its historical host graph.
SOC tags and live incoming-event prediction are not part of this release.
