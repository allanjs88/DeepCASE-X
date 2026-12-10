# Experiment 1 review on one EC2 server

## Architecture and current status

The user selected one EC2 test server for the API and web. A single CPU-only
image serves the built UI and `/api/*` on port 8000. It reads a mounted directory
containing display artifacts; it does not train or run model inference.

The review image was built locally and tested against the completed full AWS
run: HTML, readiness, training metrics, and PNG returned successfully. This is an
HTTP integration check, not a manual browser usability test.

CloudFormation creates one t3.small, a 20 GiB encrypted gp3 root volume, an IAM
role/profile, and a security group. The existing default VPC/subnet is reused.
The instance uses an auto-assigned public IPv4 for outbound ECR/S3/SSM access,
but has **no inbound ports** and binds the application to host loopback. Browser
access uses Session Manager port forwarding. No load balancer, NAT gateway,
Elastic IP, GPU, or domain is required for this test.

The root disk is disposable; originals remain in S3. The role can read only the
selected SageMaker archive and pull images from the configured repository,
plus the standard SSM managed-node permissions. The container is non-root and
has a read-only filesystem and artifact mount. Only the host needs AWS
credentials; IMDSv2 hop limit 1 is deliberate.

Unlike a training job, this server runs until stopped. EC2, EBS, public IPv4, and
storage charges apply. Standard CPU credits avoid unlimited-mode surplus charges
but may throttle a busy test server. Review [EC2 pricing](https://aws.amazon.com/ec2/pricing/on-demand/).

## 1. Verified review image and original training output

The review image was built locally and pushed to the existing ECR repository.
Its confirmed digest is saved as `DEEPCASE_REVIEW_IMAGE_DIGEST` in the ignored
`.env`. Keep it separate from the training image digest. No image rebuild is
needed for this change to instance bootstrap.

The selected full training run already exists in S3 as `model.tar.gz`. Its object
key is saved as `DEEPCASE_REVIEW_ARTIFACT_KEY`; the job name is
`DEEPCASE_REVIEW_RUN`. There is no need to upload metrics or plots again.

## 2. How the instance obtains results

On first boot, the host describes the selected training job and verifies that it
is Completed and its model archive URI matches the configured S3 object. Its IAM
role can describe only that job and read only that archive. The archive uses
KMS encryption; the role receives kms:Decrypt on the observed key, restricted
to S3 requests in this account/region. Custom key policies must also allow the
role/account; an IAM grant alone cannot override a key-policy denial.

The host downloads the archive and runs `extract_review.py`. Only regular,
size-limited `metrics.json` and `results.png` files are extracted; model weights
are never deserialized. The script writes a small job description with name,
status, and timing fields. The downloaded archive and full AWS description are
removed from the host after extraction. Originals remain in S3.

The read-only container then serves those files. This initial deployment selects
one run; automatically discovering new experiments and a UI run selector remain
future work. A new run is not picked up automatically on reboot.

From the repository root, load configuration:

```bash
set -a
source .env
set +a
export AWS_SDK_UA_APP_ID=AWSSkill-SageMaker
```

## 3. Prepare and review the launch

The initial parameters-existing-run.json has already been generated. Skip its
generation command if the file exists; the generator refuses to overwrite it.

```bash
.venv/bin/python deployment/ec2/prepare_parameters.py \
  --output experiments/runs/ec2-review/parameters-existing-run.json
aws cloudformation validate-template \
  --template-body file://deployment/ec2/review-stack.json \
  --region "$DEEPCASE_AWS_REGION" --no-cli-pager
```

`generate_template.py` embeds `bootstrap.sh` and `extract_review.py` into `review-stack.json`. Regenerate
the template after bootstrap changes. Validation does not launch resources or
prove that all account permissions or bootstrap operations will succeed.

Review the planned resources and charges before submitting the next command.
This creates the server and IAM resources and starts ongoing billing:

```bash
aws cloudformation create-stack --stack-name "$DEEPCASE_REVIEW_STACK" \
  --template-body file://deployment/ec2/review-stack.json \
  --parameters file://experiments/runs/ec2-review/parameters-existing-run.json \
  --capabilities CAPABILITY_IAM \
  --region "$DEEPCASE_AWS_REGION" --no-cli-pager
```

Bootstrap installs Docker, downloads only the SageMaker archive, pulls the
review image by digest, and starts the container. CloudFormation waits up to
20 minutes for a readiness signal. It does not report successful creation solely
because the EC2 instance exists. The user reported CREATE_COMPLETE. The bootstrap readiness signal was received; browser access is the next check.

```bash
aws cloudformation describe-stacks --stack-name "$DEEPCASE_REVIEW_STACK" \
  --query 'Stacks[0].{Status:StackStatus,Outputs:Outputs}' \
  --region "$DEEPCASE_AWS_REGION" --no-cli-pager
```

If creation fails, inspect stack events and `/var/log/cloud-init-output.log`
through Session Manager if the node is still available. Do not submit duplicate
stacks when a request's outcome is uncertain.

## 4. Open the application

The local AWS CLI requires the Session Manager plugin, which was not found on
this computer during preparation. Install it using the
[official Linux instructions](https://docs.aws.amazon.com/systems-manager/latest/userguide/install-plugin-linux.html)
and verify `session-manager-plugin --version`. The caller needs permission for
Session Manager sessions targeting this instance and its port-forward document.

After CREATE_COMPLETE:

```bash
INSTANCE_ID=$(aws cloudformation describe-stacks \
  --stack-name "$DEEPCASE_REVIEW_STACK" \
  --query 'Stacks[0].Outputs[?OutputKey==`InstanceId`].OutputValue | [0]' \
  --output text --region "$DEEPCASE_AWS_REGION")
aws ssm start-session --target "$INSTANCE_ID" \
  --document-name AWS-StartPortForwardingSession \
  --parameters '{"portNumber":["8000"],"localPortNumber":["8080"]}' \
  --region "$DEEPCASE_AWS_REGION"
```

Keep the terminal open, then visit `http://localhost:8080` in your browser.
The browser's localhost port tunnels to EC2; the application is running on AWS.
Closing the tunnel does not stop the server. See
[AWS port-forwarding documentation](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-sessions-start.html).

## 5. Stop and resume the test server

When finished testing:

```bash
aws ec2 stop-instances --instance-ids "$INSTANCE_ID" \
  --region "$DEEPCASE_AWS_REGION"
```

EBS and stored artifacts remain billable while stopped. Resume with
`aws ec2 start-instances`, wait for SSM connectivity, and reopen the tunnel. Docker
restarts the saved container automatically. Bootstrap does not rerun on reboot.
Changes to the image/run need an explicit rollout; a template update alone is not
a tested application upgrade workflow.

Deleting the stack terminates the server and deletes its root disk, role/profile,
and security group. The ECR image and original SageMaker S3 artifacts are outside the stack and
remain. Do not delete the stack merely to close a browser session.


## Current release: clusters and event graphs

On 2026-12-10, the existing server was updated to the v2 review image. The original
training results remain visible alongside the event/connection explorer and ten
exploratory embedding clusters. The two new analysis files are read from a
versioned S3 prefix. See [deployment evidence and rollout procedure](cluster-rollout.md).
The running container uses a fresh release mount; the original bootstrap mount
is preserved. A server replacement still requires the documented v2 rollout.


## Budget controls

The review server was stopped on 2026-12-10 to save compute charges. Use the
[start/stop guide](../../docs/aws-start-stop-and-budget.md) to resume it and access
the application. S3 remains unchanged. The data-analysis notebook has separate
controls; starting EC2 does not start that notebook.


## Temporary internet presentations

A password-protected Cloudflare Quick Tunnel was authorized and verified on
2026-12-10. Use the [budget and demo guide](../../docs/aws-start-stop-and-budget.md)
for credentials, bounded sessions, start/stop commands, and current session
expiry. This is a temporary presentation route, not permanent public hosting.
