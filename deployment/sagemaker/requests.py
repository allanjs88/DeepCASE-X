"""Generate reviewable SageMaker API requests locally; does not call AWS."""

import argparse
import json
import re
from pathlib import Path


def arguments(config):
    return [arg for name, value in config.items() for arg in (f"--{name}", str(value))]


def processing_input(name, uri, local):
    return {
        "InputName": name,
        "S3Input": {
            "S3Uri": uri,
            "LocalPath": local,
            "S3DataType": "S3Prefix",
            "S3InputMode": "File",
            "S3DataDistributionType": "FullyReplicated",
        },
    }


def processing_request(
    name, role, image, instance, volume, timeout, inputs, output, command
):
    return {
        "ProcessingJobName": name,
        "RoleArn": role,
        "AppSpecification": {"ImageUri": image, "ContainerArguments": command},
        "ProcessingResources": {
            "ClusterConfig": {
                "InstanceCount": 1,
                "InstanceType": instance,
                "VolumeSizeInGB": volume,
            }
        },
        "StoppingCondition": {"MaxRuntimeInSeconds": timeout},
        "ProcessingInputs": inputs,
        "ProcessingOutputConfig": {
            "Outputs": [
                {
                    "OutputName": "artifacts",
                    "S3Output": {
                        "S3Uri": output,
                        "LocalPath": "/opt/ml/processing/output",
                        "S3UploadMode": "EndOfJob",
                    },
                }
            ]
        },
    }


def build_requests(
    *, name, role, image, prefix, raw, metadata, instance, volume, timeout, config
):
    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,42}[A-Za-z0-9])?", name):
        raise ValueError(
            "Name must be 1–44 alphanumeric/hyphen characters and end with an alphanumeric"
        )
    for uri in (prefix, raw, metadata):
        if not re.fullmatch(r"s3://[^/]+/.+", uri):
            raise ValueError("Use S3 URIs with a bucket and a nonempty prefix")
    if set(config) != {"preprocessing", "training", "clustering"}:
        raise ValueError("Config must contain preprocessing, training, and clustering")
    allowed = {
        "preprocessing": {
            "fit-limit",
            "calibration-limit",
            "fit-end",
            "split-time",
            "development-end",
            "seed",
        },
        "training": {
            "epochs",
            "limit",
            "seed",
            "batch-size",
            "learning-rate",
            "patience",
            "threads",
            "device",
        },
        "clustering": {
            "iterations",
            "eps",
            "min-samples",
            "confidence",
            "development-end",
            "limit",
            "batch-size",
            "threads",
            "device",
        },
    }
    for stage, values in config.items():
        if set(values) - allowed[stage]:
            raise ValueError(
                f"Unknown {stage} configuration: {sorted(set(values) - allowed[stage])}"
            )
    prefix = prefix.rstrip("/") + "/" + name
    base = "/opt/ml/processing"
    preprocess = processing_request(
        name + "-preprocess",
        role,
        image,
        instance,
        volume,
        timeout,
        [
            processing_input("raw", raw, base + "/raw"),
            processing_input("metadata", metadata, base + "/metadata"),
        ],
        prefix + "/processed",
        [
            "preprocess",
            "--auth",
            base + "/raw/auth.txt",
            "--redteam",
            base + "/raw/redteam.txt",
            "--predictions",
            base + "/metadata/predictions_matched.csv",
            "--vocabulary",
            base + "/metadata/vocabulary.json",
            "--output",
            base + "/output/cache",
        ]
        + arguments(config["preprocessing"]),
    )
    train = {
        "TrainingJobName": name + "-train",
        "RoleArn": role,
        "AlgorithmSpecification": {"TrainingImage": image, "TrainingInputMode": "File"},
        "HyperParameters": {k: str(v) for k, v in config["training"].items()},
        "InputDataConfig": [
            {
                "ChannelName": "graphs",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": prefix + "/processed/cache/",
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
            }
        ],
        "OutputDataConfig": {"S3OutputPath": prefix + "/training"},
        "ResourceConfig": {
            "InstanceType": instance,
            "InstanceCount": 1,
            "VolumeSizeInGB": volume,
        },
        "StoppingCondition": {"MaxRuntimeInSeconds": timeout},
    }
    model_uri = prefix + "/training/" + name + "-train/output/model.tar.gz"
    cluster = processing_request(
        name + "-cluster",
        role,
        image,
        instance,
        volume,
        timeout,
        [
            processing_input("graphs", prefix + "/processed/cache/", base + "/graphs"),
            processing_input("model", model_uri, base + "/model"),
        ],
        prefix + "/review",
        [
            "cluster",
            "--cache",
            base + "/graphs/graphs.pt",
            "--model-archive",
            base + "/model/model.tar.gz",
            "--output",
            base + "/output/review",
        ]
        + arguments(config["clustering"]),
    )
    cluster["ProcessingOutputConfig"]["Outputs"][0]["S3Output"]["LocalPath"] = (
        base + "/output/review"
    )
    return {"preprocess": preprocess, "train": train, "cluster": cluster}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("name", "role", "image", "prefix", "raw", "metadata", "instance"):
        parser.add_argument(f"--{arg}", required=True)
    parser.add_argument(
        "--volume", type=int, default=100, help="GB; must fit raw data and outputs"
    )
    parser.add_argument("--timeout", type=int, default=86400)
    parser.add_argument(
        "--config", type=Path, default=Path("experiments/configs/lanl.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    opts = vars(parser.parse_args())
    output, config_path = opts.pop("output"), opts.pop("config")
    if min(opts["volume"], opts["timeout"]) < 1:
        parser.error("Volume and timeout must be positive")
    requests = build_requests(**opts, config=json.loads(config_path.read_text()))
    output.mkdir(parents=True, exist_ok=False)
    for stage, request in requests.items():
        (output / f"{stage}.json").write_text(json.dumps(request, indent=2) + "\n")
    print(f"Wrote three requests to {output}; no AWS resources were created.")


if __name__ == "__main__":
    main()
