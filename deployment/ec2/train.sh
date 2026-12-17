#!/bin/bash
set -euo pipefail
trap 'poweroff' EXIT
shutdown -h +45
export AWS_DEFAULT_REGION='${AWS::Region}'
device='${Device}'
if [[ "$device" == cpu ]]; then
    dnf install -y docker
fi
systemctl start docker
gpu_flags=""
if [[ "$device" == cuda ]]; then
    gpu_flags="--gpus all"
    nvidia-smi
    if ! docker info --format '{{json .Runtimes}}' | grep -q nvidia; then
        nvidia-ctk runtime configure --runtime=docker
        systemctl restart docker
    fi
fi
registry='${AWS::AccountId}.dkr.ecr.${AWS::Region}.amazonaws.com'
image="$registry/${RepositoryName}@${ImageDigest}"
aws ecr get-login-password | docker login --username AWS --password-stdin "$registry"
docker pull "$image"
docker logout "$registry"
mkdir -p /opt/run/{graphs,model}
cd /opt/run
aws s3 cp 's3://${ArtifactsBucket}/${GraphsKey}' graphs/graphs.pt --no-progress
set -- --epochs 30
if [[ '${Mode}' == smoke ]]; then set -- --epochs 1 --limit 128; fi
start=$SECONDS
timeout 1800 docker run --rm $gpu_flags --network none \
    -v "$PWD/graphs:/opt/ml/input/data/graphs:ro,Z" -v "$PWD/model:/opt/ml/model:Z" \
    "$image" train --device "$device" --batch-size 128 "$@"
elapsed=$((SECONDS-start))
for f in model.pt metrics.json results.png; do test -s "model/$f"; done
tar czf model.tar.gz -C model .
dest='s3://${ArtifactsBucket}/${ArtifactsKey}'
upload() {
    aws s3 cp "$1" "$2" --sse aws:kms --sse-kms-key-id '${ArtifactsKmsKeyArn}' --no-progress
}
upload model.tar.gz "$dest"
printf '{"Source":"EC2","TrainingJobName":"${TrainingJobName}","TrainingJobStatus":"Completed","TrainingTimeInSeconds":%d,"Mode":"${Mode}","SHA256":"%s"}\n' "$elapsed" "$(sha256sum model.tar.gz | cut -d' ' -f1)" > job.json
upload job.json "$dest.json"
