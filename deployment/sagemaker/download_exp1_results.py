"""Download a completed Experiment 1 job and safely unpack its reports. No training."""

import argparse
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

EXPECTED = {
    "model.pt",
    "interpreter.npz",
    "validation.npz",
    "metrics.json",
    "results.md",
    "results.png",
    "results.svg",
}


def aws(*args, region):
    env = dict(os.environ, AWS_SDK_UA_APP_ID="AWSSkill-SageMaker", AWS_PAGER="")
    result = subprocess.run(
        ["aws", *args, "--region", region, "--no-cli-pager"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def unpack(archive, output):
    with tarfile.open(archive, "r:gz") as bundle:
        found = set()
        for member in bundle.getmembers():
            name = member.name.removeprefix("./")
            if member.isdir() and name in ("", "."):
                continue
            if name not in EXPECTED or not member.isfile() or name in found:
                raise ValueError(f"Unexpected archive member: {member.name}")
            with (
                bundle.extractfile(member) as source,
                (output / name).open("xb") as dest,
            ):
                shutil.copyfileobj(source, dest)
            found.add(name)
        if found != EXPECTED:
            raise ValueError(f"Missing artifacts: {sorted(EXPECTED - found)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--request", type=Path, default=Path("experiments/runs/aws-smoke/request.json")
    )
    parser.add_argument("--region", default=os.environ.get("DEEPCASE_AWS_REGION"))
    parser.add_argument(
        "--output-root", type=Path, default=Path("experiments/runs/aws-results")
    )
    args = parser.parse_args()
    if not args.region:
        parser.error("Load .env or supply --region")
    request = json.loads(args.request.read_text())
    name = request["TrainingJobName"]
    description = json.loads(
        aws(
            "sagemaker",
            "describe-training-job",
            "--training-job-name",
            name,
            "--output",
            "json",
            region=args.region,
        )
    )
    if description["TrainingJobStatus"] != "Completed":
        raise RuntimeError(
            f"Job is {description['TrainingJobStatus']}; download requires Completed"
        )
    uri = description["ModelArtifacts"]["S3ModelArtifacts"]
    destination = args.output_root / name
    if destination.exists():
        raise FileExistsError(f"Results already exist: {destination}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_root, prefix=".download-") as temp:
        work = Path(temp)
        (work / "job-description.json").write_text(
            json.dumps(description, indent=2) + "\n"
        )
        aws(
            "s3",
            "cp",
            uri,
            str(work / "model.tar.gz"),
            "--no-progress",
            region=args.region,
        )
        unpack(work / "model.tar.gz", work)
        # Log access is useful evidence but does not invalidate downloaded model artifacts.
        try:
            logs = json.loads(
                aws(
                    "logs",
                    "filter-log-events",
                    "--log-group-name",
                    "/aws/sagemaker/TrainingJobs",
                    "--log-stream-name-prefix",
                    name + "/",
                    "--output",
                    "json",
                    region=args.region,
                )
            )
            (work / "training.log").write_text(
                "\n".join(e["message"] for e in logs.get("events", [])) + "\n"
            )
        except subprocess.CalledProcessError:
            print("Artifacts downloaded; CloudWatch logs could not be read.")
        work.rename(destination)
    metrics = json.loads((destination / "metrics.json").read_text())
    print(
        json.dumps(
            {
                "directory": str(destination.resolve()),
                "status": "Completed",
                "device": metrics.get("device"),
                "smoke_run": metrics.get("smoke_run"),
                "precision": metrics["validation_precision"],
                "recall": metrics["validation_recall"],
                "f1": metrics["validation_f1"],
                "best_epoch": metrics["best_epoch"],
                "training_seconds": description.get("TrainingTimeInSeconds"),
                "billable_seconds": description.get("BillableTimeInSeconds"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
