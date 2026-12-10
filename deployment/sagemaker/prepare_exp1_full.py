"""Prepare a full Experiment 1 request offline; never submit an AWS job."""

import argparse
import json
import os
from pathlib import Path

from prepare_exp1_smoke import build_request as build_smoke_request


def build_request(env):
    request = build_smoke_request(env)
    request["TrainingJobName"] = request["TrainingJobName"].replace("-smoke-", "-full-", 1)
    request["HyperParameters"]["epochs"] = "30"
    del request["HyperParameters"]["limit"]
    request["StoppingCondition"]["MaxRuntimeInSeconds"] = 1800
    request["OutputDataConfig"]["S3OutputPath"] = (
        env["DEEPCASE_S3_OUTPUT_URI"].rstrip("/") + "/exp1-full"
    )
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("experiments/runs/aws-full/request.json"))
    args = parser.parse_args()
    request = build_request(os.environ)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(request, stream, indent=2)
        stream.write("\n")
    print(f"Prepared {args.output}; no AWS job submitted.")


if __name__ == "__main__":
    main()
