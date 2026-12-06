"""Write an offline Experiment 1 smoke request. This script never calls AWS."""

import argparse
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path


def build_request(env):
    required = [
        "DEEPCASE_SAGEMAKER_ROLE_ARN",
        "DEEPCASE_S3_GRAPHS_URI",
        "DEEPCASE_S3_OUTPUT_URI",
        "DEEPCASE_ECR_REPOSITORY_URI",
        "DEEPCASE_IMAGE_DIGEST",
        "DEEPCASE_TRAINING_INSTANCE",
    ]
    missing = [key for key in required if not env.get(key)]
    if missing:
        raise ValueError(f"Load .env first. Missing: {', '.join(missing)}")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", env["DEEPCASE_IMAGE_DIGEST"]):
        raise ValueError("Expected an ECR SHA-256 image digest")
    for key in ("DEEPCASE_S3_GRAPHS_URI", "DEEPCASE_S3_OUTPUT_URI"):
        if not re.fullmatch(r"s3://[^/]+/.+", env[key]):
            raise ValueError(f"Invalid S3 prefix: {key}")
    name = (
        "deepcase-exp1-smoke-"
        + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        + "-"
        + uuid.uuid4().hex[:6]
    )
    return {
        "TrainingJobName": name,
        "RoleArn": env["DEEPCASE_SAGEMAKER_ROLE_ARN"],
        "AlgorithmSpecification": {
            "TrainingImage": env["DEEPCASE_ECR_REPOSITORY_URI"]
            + "@"
            + env["DEEPCASE_IMAGE_DIGEST"],
            "TrainingInputMode": "File",
        },
        "HyperParameters": {
            "experiment": "gnn-exp1",
            "epochs": "1",
            "limit": "128",
            "batch-size": "128",
            "device": "cuda",
        },
        "InputDataConfig": [
            {
                "ChannelName": "graphs",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": env["DEEPCASE_S3_GRAPHS_URI"],
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
            }
        ],
        "OutputDataConfig": {
            "S3OutputPath": env["DEEPCASE_S3_OUTPUT_URI"].rstrip("/") + "/exp1-smoke"
        },
        "ResourceConfig": {
            "InstanceType": env["DEEPCASE_TRAINING_INSTANCE"],
            "InstanceCount": 1,
            "VolumeSizeInGB": 30,
        },
        "StoppingCondition": {"MaxRuntimeInSeconds": 600},
        "EnableManagedSpotTraining": False,
        "Environment": {"MPLCONFIGDIR": "/tmp/deepcase-matplotlib"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/runs/aws-smoke/request.json")
    )
    args = parser.parse_args()
    request = build_request(os.environ)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(request, stream, indent=2)
        stream.write("\n")
    print(f"Prepared {args.output}; no AWS job submitted.")


if __name__ == "__main__":
    main()
