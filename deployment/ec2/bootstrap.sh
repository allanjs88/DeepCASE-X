#!/bin/bash
# CloudFormation substitutes the named template parameters in this script.
set -euo pipefail
export AWS_DEFAULT_REGION='${AWS::Region}'
export AWS_SDK_UA_APP_ID=AWSSkill-SageMaker
dnf install -y docker aws-cfn-bootstrap
trap '/opt/aws/bin/cfn-signal -e $? --stack "${AWS::StackName}" --resource Server --region "${AWS::Region}"' EXIT
systemctl enable --now docker amazon-ssm-agent
install -d -m 755 /opt/deepcase/training
aws sagemaker describe-training-job --training-job-name '${TrainingJobName}' \
  --output json > /opt/deepcase/job.json
python3 - <<'CHECK'
import json
job = json.load(open('/opt/deepcase/job.json'))
assert job['TrainingJobStatus'] == 'Completed', 'Training is not complete'
assert job['ModelArtifacts']['S3ModelArtifacts'] == 's3://${ArtifactsBucket}/${ArtifactsKey}', 'Artifact URI mismatch'
CHECK
aws s3 cp 's3://${ArtifactsBucket}/${ArtifactsKey}' /opt/deepcase/model.tar.gz --no-progress
# EXTRACT_REVIEW_SCRIPT
python3 /opt/deepcase/extract_review.py --archive /opt/deepcase/model.tar.gz \
  --description /opt/deepcase/job.json --output /opt/deepcase/training
rm /opt/deepcase/model.tar.gz /opt/deepcase/job.json
aws ecr get-login-password | docker login --username AWS --password-stdin '${AWS::AccountId}.dkr.ecr.${AWS::Region}.amazonaws.com'
docker pull '${AWS::AccountId}.dkr.ecr.${AWS::Region}.amazonaws.com/${RepositoryName}@${ImageDigest}'
docker logout '${AWS::AccountId}.dkr.ecr.${AWS::Region}.amazonaws.com'
docker run -d --name deepcase-review --restart unless-stopped \
  --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  --log-opt max-size=10m --log-opt max-file=3 \
  -p 127.0.0.1:8000:8000 \
  -v /opt/deepcase/training:/artifacts/training:ro,Z \
  '${AWS::AccountId}.dkr.ecr.${AWS::Region}.amazonaws.com/${RepositoryName}@${ImageDigest}'
for attempt in $(seq 1 30); do
    if curl --fail --silent http://127.0.0.1:8000/api/ready; then
        exit 0
    fi
    sleep 2
done
exit 1
