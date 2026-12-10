# Present DeepCASE from a Mac through AWS Session Manager

Last updated: 2026-12-10.

Run these commands on the Mac used for the presentation. DeepCASE continues to
run on EC2; the Mac only needs AWS CLI, the Session Manager plugin, and a browser.
The repository, Docker, dataset, model and Cloudflare are not needed on the Mac.
Use this access method only where your company permits Session Manager tunnels.
AWS Console access alone does not guarantee that port forwarding is allowed.

## 1. Install AWS CLI v2

Download and open the [official macOS installer](https://awscli.amazonaws.com/AWSCLIV2.pkg)
and follow its prompts. Alternatively, in macOS Terminal:

```bash
cd ~/Downloads
curl --fail --location https://awscli.amazonaws.com/AWSCLIV2.pkg \
  --output AWSCLIV2.pkg
sudo installer -pkg AWSCLIV2.pkg -target /
aws --version
```

Browser-based `aws login` requires version 2.32.0 or later. If installation is
restricted on this Mac, ask IT to install the tools.

## 2. Install the Session Manager plugin

This block selects Apple Silicon or Intel based on the Terminal architecture:

```bash
cd ~/Downloads
case "$(uname -m)" in
  arm64) SSM_MAC_PLATFORM=mac_arm64 ;;
  x86_64) SSM_MAC_PLATFORM=mac ;;
esac

curl --fail --location \
  "https://s3.amazonaws.com/session-manager-downloads/plugin/latest/$SSM_MAC_PLATFORM/session-manager-plugin.pkg" \
  --output session-manager-plugin.pkg

sudo installer -pkg session-manager-plugin.pkg -target /
sudo mkdir -p /usr/local/bin

if [ ! -e /usr/local/bin/session-manager-plugin ]; then
  sudo ln -s \
    /usr/local/sessionmanagerplugin/bin/session-manager-plugin \
    /usr/local/bin/session-manager-plugin
fi

session-manager-plugin --version
```

`sudo` requests your Mac password; typed characters are not displayed. If the
command is not found, reopen Terminal and check that `/usr/local/bin` is in PATH.

## 3. Configure the target and sign in

Use the Ohio region. Copy the review server's instance ID from **EC2 → Instances**
or the review CloudFormation stack's **Outputs → InstanceId**. Replace the
placeholder below before continuing. Account-specific values belong in your
local ignored `.env` when using the repository; never commit credentials.

```bash
export DEEPCASE_AWS_REGION=us-east-2
export DEEPCASE_REVIEW_INSTANCE_ID='REPLACE_WITH_REVIEW_INSTANCE_ID'

aws login --region "$DEEPCASE_AWS_REGION"
aws sts get-caller-identity --region "$DEEPCASE_AWS_REGION"
```

Complete sign-in in the browser using the AWS identity authorized for DeepCASE.
Confirm that the returned account matches the account containing the review EC2
instance. No access keys need to be copied from another computer. If you already
use an IAM Identity Center profile, retain that workflow (`aws sso login --profile
YOUR_PROFILE`) and set `AWS_PROFILE` to that profile for the commands below.

## 4. Start the review server

In the AWS Console, select **US East (Ohio) → EC2 → Instances**, select the review
server, and choose **Instance state → Start instance** if it is stopped. Wait for
its status checks to pass. Alternatively:

```bash
aws ec2 start-instances \
  --instance-ids "$DEEPCASE_REVIEW_INSTANCE_ID" \
  --region "$DEEPCASE_AWS_REGION"

aws ec2 wait instance-running \
  --instance-ids "$DEEPCASE_REVIEW_INSTANCE_ID" \
  --region "$DEEPCASE_AWS_REGION"

aws ec2 wait instance-status-ok \
  --instance-ids "$DEEPCASE_REVIEW_INSTANCE_ID" \
  --region "$DEEPCASE_AWS_REGION"
```

Only start the review EC2 server. SageMaker training and the separate analysis
notebook are not required. Compute billing resumes when the instance starts.

## 5. Open the tunnel and browser

Run this in Terminal on the Mac, not AWS CloudShell or the EC2 browser terminal:

```bash
aws ssm start-session \
  --target "$DEEPCASE_REVIEW_INSTANCE_ID" \
  --document-name AWS-StartPortForwardingSession \
  --parameters '{"portNumber":["8000"],"localPortNumber":["8080"]}' \
  --region "$DEEPCASE_AWS_REGION"
```

Keep this terminal open. Open **http://localhost:8080** in Safari, Chrome or
Firefox. Alternatively, use a second Terminal tab:

```bash
open http://localhost:8080
```

The connection is: Mac browser → local port 8080 → Session Manager → EC2 port
8000. A tunnel running on another computer does not expose localhost on this Mac.
The AWS Console's **Connect → Session Manager** button opens a shell, not the
DeepCASE web interface.

## 6. Finish and stop compute

Press **Control+C** in the tunnel terminal, then stop the review instance:

```bash
aws ec2 stop-instances \
  --instance-ids "$DEEPCASE_REVIEW_INSTANCE_ID" \
  --region "$DEEPCASE_AWS_REGION"

aws ec2 wait instance-stopped \
  --instance-ids "$DEEPCASE_REVIEW_INSTANCE_ID" \
  --region "$DEEPCASE_AWS_REGION"

aws ec2 describe-instances \
  --instance-ids "$DEEPCASE_REVIEW_INSTANCE_ID" \
  --query 'Reservations[0].Instances[0].State.Name' \
  --output text \
  --region "$DEEPCASE_AWS_REGION" \
  --no-cli-pager
```

Expected final state: `stopped`. In the Console, **Instance state → Stop instance**
is equivalent. Do not choose **Terminate**. Closing the browser or tunnel alone
does not stop EC2 charges. These commands leave S3 unchanged. Retained storage
can still incur charges; see [start/stop and budget guidance](aws-start-stop-and-budget.md).

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| `TargetNotConnected` | Confirm the region and instance ID, ensure EC2 is running, and allow SSM to reconnect after startup. |
| `SessionManagerPlugin is not found` | Verify step 2 and the Terminal PATH. |
| `AccessDeniedException` | Check the signed-in identity and its permission to start a port-forwarding session on this instance. Console sign-in alone does not grant it. |
| Port 8080 already in use | Change only `localPortNumber` to `8082`, then open `http://localhost:8082`. |
| Browser cannot connect | Ensure the tunnel is still running on this Mac. If the session reports a remote connection failure, check the review container on EC2. |
| Corporate network blocks the session | Ask IT to approve the access method; do not assume a localhost address bypasses corporate policy. |

## AWS references

- [AWS CLI installation](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)
- [Session Manager plugin installation for macOS](https://docs.aws.amazon.com/systems-manager/latest/userguide/install-plugin-macos-overview.html)
- [Browser-based AWS CLI sign-in](https://docs.aws.amazon.com/signin/latest/userguide/command-line-sign-in.html)
- [Session Manager sessions and port forwarding](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-sessions-start.html)
