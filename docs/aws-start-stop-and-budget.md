# DeepCASE AWS: start, stop, and preserve data

Last updated: 2026-12-10. Budget: $116 for six months of testing. Actual account
values and any demo credentials belong in the Git-ignored `.env`, never in this
document. Commands below run from the DeepCASE-X repository root.

## Current scope and presentation status

Latest verification on 2026-12-10: EC2 was restarted for the explicitly authorized
presentation session. Its OS shutdown is scheduled for **10:16 a.m. Costa Rica
time on 2026-12-10**. The analysis notebook remains **Stopped**. S3 was not
modified. The lifecycle helper passed four no-network safety tests, including
stack ownership and idempotent stop checks.

- The EC2 review server hosts the API, UI, training results, event graphs, and
  exploratory clusters. Stop it when not testing or presenting.
- The SageMaker analysis notebook is separate. The user chose to leave it stopped
  and start it only when needed for data analysis.
- The inventory found no active DeepCASE-named training or processing jobs and no
  DeepCASE-named inference endpoints in the configured region. This is not an
  account-wide audit of unrelated workloads, Studio applications, or other regions.
- S3 buckets, dataset objects, trained models, and analysis outputs are unchanged.
- The user explicitly authorized Cloudflare to relay the private training/event
  data. The temporary link is now active and password protected. Anonymous UI/API
  requests and wrong credentials returned 401; authenticated HTML, JavaScript,
  and cluster requests passed. The observed URL and verification are saved in
  the ignored `experiments/runs/ec2-review/demo-verification.json` file. URLs expire
  when the tunnel ends and should not be treated as permanent deployment addresses.

## 1. Load configuration

```bash
cd /home/allanmurillo/Documents/src/deepcase/DeepCASE-GNN/DeepCASE-X
set -a
source .env
set +a
export AWS_SDK_UA_APP_ID=AWSSkill-SageMaker
```

An expired login must be refreshed before AWS commands will work. Never paste
AWS access keys, session tokens, or passwords into this document.

## 2. Stop the EC2 review server

The helper resolves the instance from the configured CloudFormation stack and
checks stack ownership and EBS storage before acting. It never changes S3.

```bash
.venv/bin/python deployment/ec2/manage_review.py stop --wait
.venv/bin/python deployment/ec2/manage_review.py status
```

`Confirmed stopped` is the completion signal. A stop request initially returns
`stopping`; wait until `stopped` before assuming compute billing has ended.
Closing a browser, SSM tunnel, or local terminal does not stop EC2.
Stopping the instance also stops its application containers and any tunnel on it.

Equivalent AWS CLI commands, without the helper's ownership guard:

```bash
INSTANCE_ID=$(aws cloudformation describe-stacks \
  --stack-name "$DEEPCASE_REVIEW_STACK" \
  --query 'Stacks[0].Outputs[?OutputKey==`InstanceId`].OutputValue | [0]' \
  --output text --region "$DEEPCASE_AWS_REGION")
aws ec2 stop-instances --instance-ids "$INSTANCE_ID" \
  --region "$DEEPCASE_AWS_REGION"
aws ec2 wait instance-stopped --instance-ids "$INSTANCE_ID" \
  --region "$DEEPCASE_AWS_REGION"
```

## 3. Start EC2 for testing and open the private browser tunnel

For a separate presentation Mac, follow the [macOS setup and tunnel guide](macos-presentation-access.md). It does not require cloning the repository.

```bash
.venv/bin/python deployment/ec2/manage_review.py start --wait
.venv/bin/python deployment/ec2/manage_review.py tunnel
```

Start waits for EC2's running state, not SSM or application readiness. If the
tunnel reports TargetNotConnected, allow the SSM agent time to reconnect and retry.
Keep the tunnel terminal open and visit http://localhost:8080. Docker's restart
policy starts the saved review container, including the deployed cluster release.

Compute billing resumes when the instance starts. Its auto-assigned public IP
may change after stop/start; Session Manager targets the stable instance ID.
Run `stop --wait` at the end of testing. There is currently no automatic shutdown
for an ordinary `start` operation.

## 4. Analysis notebook: independent start/stop controls

The notebook is configured through `DEEPCASE_ANALYSIS_NOTEBOOK` in `.env`. An
InService notebook charges for compute even if its browser tab is closed or its
kernels are idle. Save files and finish needed computations before stopping:
volatile kernel state and unsaved work do not survive, but persisted notebook
files on its storage do. S3 is unaffected.

Check status:

```bash
aws sagemaker describe-notebook-instance \
  --notebook-instance-name "$DEEPCASE_ANALYSIS_NOTEBOOK" \
  --query '{Name:NotebookInstanceName,Status:NotebookInstanceStatus,Type:InstanceType}' \
  --region "$DEEPCASE_AWS_REGION" --no-cli-pager
```

Stop after data analysis:

```bash
aws sagemaker stop-notebook-instance \
  --notebook-instance-name "$DEEPCASE_ANALYSIS_NOTEBOOK" \
  --region "$DEEPCASE_AWS_REGION"
aws sagemaker wait notebook-instance-stopped \
  --notebook-instance-name "$DEEPCASE_ANALYSIS_NOTEBOOK" \
  --region "$DEEPCASE_AWS_REGION"
```

Start only when needed:

```bash
aws sagemaker start-notebook-instance \
  --notebook-instance-name "$DEEPCASE_ANALYSIS_NOTEBOOK" \
  --region "$DEEPCASE_AWS_REGION"
aws sagemaker wait notebook-instance-in-service \
  --notebook-instance-name "$DEEPCASE_ANALYSIS_NOTEBOOK" \
  --region "$DEEPCASE_AWS_REGION"
```

Skip start/stop when it is already in the requested state. Use the SageMaker
console to open the notebook once it is InService. These commands concern a
classic notebook instance, not SageMaker Studio applications.

## 5. Training and processing jobs

Completed jobs already release their compute. Do not stop or delete them merely
to save compute. Check for unfinished project jobs:

```bash
aws sagemaker list-training-jobs --name-contains deepcase \
  --status-equals InProgress --region "$DEEPCASE_AWS_REGION" --no-cli-pager
aws sagemaker list-processing-jobs --name-contains deepcase \
  --status-equals InProgress --region "$DEEPCASE_AWS_REGION" --no-cli-pager
```

Only if you deliberately want to cancel a particular unfinished job, set its
exact name and run one of the following. These are cancellations, not pauses;
uncheckpointed work may be lost and expected final outputs may not be produced.
Existing S3 objects are not deleted.

```bash
# Replace the placeholder with the exact active job you intend to cancel.
JOB_TO_CANCEL='<active-training-job-name>'
aws sagemaker stop-training-job --training-job-name "$JOB_TO_CANCEL" \
  --region "$DEEPCASE_AWS_REGION"

PROCESSING_TO_CANCEL='<active-processing-job-name>'
aws sagemaker stop-processing-job --processing-job-name "$PROCESSING_TO_CANCEL" \
  --region "$DEEPCASE_AWS_REGION"
```

After cancellation, describe that exact job until it reports Stopped or another
terminal status. Do not blindly run cancellation commands against completed runs.

## 6. What still costs money while compute is stopped?

| Resource | What to do | Remaining cost |
| --- | --- | --- |
| S3 | Keep unchanged as requested | Stored data and requests |
| EC2 root disk (20 GiB gp3) | Keep for restart | Provisioned disk storage |
| Notebook disk (5 GiB) | Keep saved analysis files | Notebook storage |
| ECR | Keep training/review images | Stored image layers |
| CloudWatch Logs | Keep for diagnostics | Retained logs and any ingestion |
| Auto-assigned EC2 public IPv4 | Released on stop | Charged while allocated/running |
| CloudFormation/IAM/security group | Keep stack/configuration | No compute to stop in these resources themselves |

Do not terminate the instance, delete the stack, delete notebook instances, prune
ECR images, or delete S3 objects as a substitute for these stop commands.
An Elastic IP, if separately allocated later, is different: it can remain billable
while an instance is stopped. No Elastic IP was provisioned for this stack.

No load balancer or NAT gateway was created by this deployment. They and other
services cannot all be "paused" like EC2; inspect any future resources separately.
An always-on SageMaker inference endpoint may also need explicit teardown or a
supported scale-to-zero design; none was found in the DeepCASE inventory.

Stopping compute does **not** make the account free. The remaining storage costs
need room in the $116 budget. Budget alerts are useful notifications, not hard
spending caps. Existing credits, taxes, regional prices, and unrelated usage must
be checked in Billing before relying on a six-month spending estimate.

## 7. Temporary public presentations

The proposed free Quick Tunnel relays traffic through Cloudflare. A loopback-only
Nginx proxy will require a strong password for every UI/API request. Credentials
are stored only in the ignored `.env`; EC2 receives a password hash. No security
group inbound ports will be opened. Anyone who receives the URL and credentials
can view the exposed experiment/event data.

The user explicitly authorized this Cloudflare transfer on 2026-12-10. A demo
session has a bounded lifetime and OS shutdown schedule. The helper verifies
that OS shutdown stops rather than terminates EC2. The link changes each session
and has no uptime guarantee. The analysis notebook is independent and stays stopped.

After loading `.env`, start EC2 if needed and wait for SSM connectivity:

```bash
.venv/bin/python deployment/ec2/manage_review.py start --wait
.venv/bin/python deployment/ec2/manage_review.py demo-start --minutes 120
```

The command prints `DEMO_URL=...`. Open that HTTPS address from the presentation
computer. Log in with `DEEPCASE_DEMO_USER` and `DEEPCASE_DEMO_PASSWORD` from your
local `.env`. Share credentials privately, separately from the URL; do not put
them into slides or commit them to Git. The server stores only a password hash.

`--minutes` accepts 5–240. The OS shutdown timer starts before package setup, so
the public link's usable lifetime is slightly shorter than the requested period.
Calling demo-start again replaces the link and reschedules shutdown. Ordinary
EC2 reboot/start does not recreate a transient public tunnel or its shutdown
schedule: run demo-start explicitly for each presentation.

Check the tunnel and scheduled stop:

```bash
.venv/bin/python deployment/ec2/manage_review.py demo-status
```

Close internet access while retaining the existing scheduled shutdown:

```bash
.venv/bin/python deployment/ec2/manage_review.py demo-stop
```

Stop compute immediately when the presentation is over:

```bash
.venv/bin/python deployment/ec2/manage_review.py stop --wait
```

The tunnel/proxy are transient services with lifetime limits, and EC2 has an OS
shutdown scheduled as an additional cost control. Even if setup fails after the
schedule is installed, the EC2 stop remains scheduled. Check status rather than
assuming setup succeeded. Stopping EC2 closes the link and preserves its EBS
volume; storage charges continue. Neither start nor stop changes S3.

## References

- [EC2 stop and start](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/Stop_Start.html)
- [Stop a SageMaker notebook](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_StopNotebookInstance.html)
- [SageMaker pricing](https://aws.amazon.com/sagemaker/ai/pricing/)
- [AWS public IPv4 pricing](https://aws.amazon.com/vpc/pricing/)
- [Cloudflare Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)
