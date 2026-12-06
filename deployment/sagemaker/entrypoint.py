"""Container adapter for SageMaker File-mode training and Processing jobs."""

import argparse
import json
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path


def training_arguments(config, channel, output):
    allowed = {
        "epochs",
        "limit",
        "seed",
        "batch-size",
        "learning-rate",
        "patience",
        "threads",
        "device",
    }
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unsupported training hyperparameters: {sorted(unknown)}")
    args = ["--cache", str(Path(channel) / "graphs.pt"), "--output", str(output)]
    for name, value in config.items():
        args.extend([f"--{name}", str(value)])
    return args


def run_baseline(config, channel, output, extra_args):
    """Run exp1 in a fresh directory, then publish model, metrics, and plots."""
    from deepcase_x.artifacts import new_output
    from deepcase_x.baselines.gnn_exp1.main import main as train
    from deepcase_x.baselines.gnn_exp1.plot_results import main as plot

    allowed = {"epochs", "limit", "batch-size", "device"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unsupported Experiment 1 hyperparameters: {sorted(unknown)}")
    # Help must not create output directories or start a job.
    if "--help" in extra_args or "-h" in extra_args:
        train(["--help"])
        return
    destination = new_output(output)
    with tempfile.TemporaryDirectory(prefix="deepcase-exp1-") as temp:
        run = Path(temp) / "run"
        defaults = training_arguments(config, channel, run)
        train(defaults + extra_args)
        plot(["--run", str(run)])
        for artifact in run.iterdir():
            if artifact.is_file():
                shutil.copy2(artifact, destination / artifact.name)
    print(f"Experiment 1 model, metrics, and plots saved to {destination}", flush=True)


def extract_model(archive, destination):
    """Read only the regular model.pt member; never extract archive paths."""
    with tarfile.open(archive, "r:gz") as bundle:
        candidates = [
            m
            for m in bundle.getmembers()
            if m.name in ("model.pt", "./model.pt") and m.isfile()
        ]
        if len(candidates) != 1:
            raise ValueError("Model archive must contain exactly one regular model.pt")
        with (
            bundle.extractfile(candidates[0]) as source,
            Path(destination).open("wb") as target,
        ):
            import shutil

            shutil.copyfileobj(source, target)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise ValueError("Expected train, preprocess, or cluster")
    command, args = argv[0], argv[1:]
    if command == "train":
        config_path = Path(
            os.environ.get(
                "DEEPCASE_HYPERPARAMETERS", "/opt/ml/input/config/hyperparameters.json"
            )
        )
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        experiment = config.pop(
            "experiment", os.environ.get("DEEPCASE_EXPERIMENT", "hybrid")
        )
        channel = os.environ.get("SM_CHANNEL_GRAPHS", "/opt/ml/input/data/graphs")
        output = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
        print(f"Experiment: {experiment}", flush=True)
        if experiment == "gnn-exp1":
            run_baseline(config, channel, output, args)
        elif experiment == "hybrid":
            from deepcase_x.training.train import main as run

            run(training_arguments(config, channel, output) + args)
        else:
            raise ValueError(f"Unknown experiment: {experiment}")
    elif command == "preprocess":
        from deepcase_x.preprocessing.generate_graphs import main as run

        run(args)
    elif command == "cluster":
        from deepcase_x.interpreter.cluster import main as run

        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--model-archive", type=Path)
        parsed, remaining = parser.parse_known_args(args)
        if parsed.model_archive:
            with tempfile.TemporaryDirectory() as temp:
                model = Path(temp) / "model.pt"
                extract_model(parsed.model_archive, model)
                run(["--model", str(model)] + remaining)
        else:
            run(remaining)
    else:
        raise ValueError(f"Unknown job command: {command}")


if __name__ == "__main__":
    main()
