#!/bin/bash
# Run on EC2 through SSM. Arguments: region, digest-pinned image URI, analysis S3 prefix.
set -euo pipefail
export AWS_DEFAULT_REGION="$1"
image="$2"
analysis="$3"
registry="${image%%/*}"
release=$(mktemp -d /opt/deepcase/review-release-XXXXXXXX)
chmod 755 "$release"
for file in metrics.json results.png job-description.json; do
    cp /opt/deepcase/training/"$file" "$release/$file"
done
for file in event-review.json embedding-clusters.json; do
    aws s3 cp "$analysis/$file" "$release/$file" --no-progress
    chmod 644 "$release/$file"
done
aws ecr get-login-password | docker login --username AWS --password-stdin "$registry"
docker pull "$image"
docker logout "$registry"
candidate="deepcase-review-check-$(date +%s)"
cleanup() { docker rm -f "$candidate" >/dev/null 2>&1 || true; }
trap cleanup EXIT
start() {
    docker run -d --name "$1" --restart unless-stopped --read-only --tmpfs /tmp \
      --cap-drop ALL --security-opt no-new-privileges \
      --log-opt max-size=10m --log-opt max-file=3 \
      -p "127.0.0.1:$2:8000" -v "$release:/artifacts/training:ro,Z" "$image"
}
check() {
    local port="$1"
    for attempt in $(seq 1 30); do
        if curl --fail --silent "http://127.0.0.1:$port/api/training/clusters" >/dev/null && \
           curl --fail --silent "http://127.0.0.1:$port/api/training/summary" >/dev/null && \
           curl --fail --silent "http://127.0.0.1:$port/" >/dev/null; then return 0; fi
        sleep 2
    done
    return 1
}
start "$candidate" 8001
check 8001
cleanup
previous="deepcase-review-previous-$(date +%s)"
docker stop deepcase-review
docker rename deepcase-review "$previous"
if start deepcase-review 8000 && check 8000; then
    echo "Review update ready. Previous container retained as $previous."
else
    docker rm -f deepcase-review || true
    docker rename "$previous" deepcase-review
    docker start deepcase-review
    echo 'Update failed; previous container restored.' >&2
    exit 1
fi
