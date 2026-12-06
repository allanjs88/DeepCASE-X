"""Check SageMaker channel/output wiring and safe model archive handling offline."""

import importlib.util
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "deployment/sagemaker" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SageMakerTest(unittest.TestCase):
    def test_stage_artifacts_connect(self):
        requests = load("requests").build_requests(
            name="smoke",
            role="arn:aws:iam::123456789012:role/test",
            image="example-image",
            prefix="s3://example/jobs",
            raw="s3://example/raw",
            metadata="s3://example/metadata",
            instance="ml.m5.xlarge",
            volume=100,
            timeout=600,
            config=json.loads((ROOT / "experiments/configs/lanl.json").read_text()),
        )
        train, cluster = requests["train"], requests["cluster"]
        self.assertEqual(
            train["InputDataConfig"][0]["DataSource"]["S3DataSource"]["S3Uri"],
            "s3://example/jobs/smoke/processed/cache/",
        )
        model = cluster["ProcessingInputs"][1]["S3Input"]["S3Uri"]
        self.assertEqual(
            model, "s3://example/jobs/smoke/training/smoke-train/output/model.tar.gz"
        )
        self.assertEqual(
            cluster["AppSpecification"]["ContainerArguments"][0], "cluster"
        )
        self.assertEqual(train["ResourceConfig"]["InstanceCount"], 1)
        self.assertEqual(
            cluster["ProcessingOutputConfig"]["Outputs"][0]["S3Output"]["LocalPath"],
            "/opt/ml/processing/output/review",
        )

    def test_training_adapter_uses_native_paths_and_rejects_unknown_parameters(self):
        entry = load("entrypoint")
        args = entry.training_arguments(
            {"epochs": "2"}, "/input/graphs", "/output/model"
        )
        self.assertEqual(
            args,
            [
                "--cache",
                "/input/graphs/graphs.pt",
                "--output",
                "/output/model",
                "--epochs",
                "2",
            ],
        )
        with self.assertRaises(ValueError):
            entry.training_arguments({"bogus": "1"}, "/in", "/out")
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "params.json"
            config.write_text('{"epochs":"2"}')
            with (
                patch.dict(
                    "os.environ",
                    {
                        "DEEPCASE_HYPERPARAMETERS": str(config),
                        "SM_CHANNEL_GRAPHS": "/input/graphs",
                        "SM_MODEL_DIR": "/output/model",
                    },
                ),
                patch("deepcase_x.training.train.main") as run,
            ):
                entry.main(["train"])
                run.assert_called_once_with(args)

    def test_model_archive_does_not_extract_paths(self):
        entry = load("entrypoint")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "model.tar.gz"
            with tarfile.open(archive, "w:gz") as bundle:
                for name in ("model.pt", "../escape"):
                    info = tarfile.TarInfo(name)
                    info.size = 3
                    bundle.addfile(info, io.BytesIO(b"abc"))
            entry.extract_model(archive, root / "model.pt")
            self.assertEqual((root / "model.pt").read_bytes(), b"abc")
            self.assertEqual(
                sorted(p.name for p in root.iterdir()), ["model.pt", "model.tar.gz"]
            )
            with tarfile.open(archive, "w:gz") as bundle:
                info = tarfile.TarInfo("model.pt")
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                bundle.addfile(info)
            with self.assertRaises(ValueError):
                entry.extract_model(archive, root / "bad.pt")


if __name__ == "__main__":
    unittest.main()


class ExperimentOneAdapterTest(unittest.TestCase):
    def test_baseline_runs_and_exports_reports_to_existing_empty_model_dir(self):
        from tests.test_pipeline import fixture

        entry = load("entrypoint")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / "graphs.pt")
            output = root / "model"
            output.mkdir()  # SageMaker supplies this directory.
            params = root / "hyperparameters.json"
            params.write_text(
                json.dumps(
                    {
                        "experiment": "gnn-exp1",
                        "epochs": "1",
                        "device": "cpu",
                        "batch-size": "2",
                    }
                )
            )
            with patch.dict(
                "os.environ",
                {
                    "DEEPCASE_HYPERPARAMETERS": str(params),
                    "SM_CHANNEL_GRAPHS": str(root),
                    "SM_MODEL_DIR": str(output),
                },
            ):
                entry.main(["train"])
                expected = {
                    "model.pt",
                    "interpreter.npz",
                    "validation.npz",
                    "metrics.json",
                    "results.md",
                    "results.png",
                    "results.svg",
                }
                self.assertTrue(expected.issubset({p.name for p in output.iterdir()}))
                self.assertEqual(
                    json.loads((output / "metrics.json").read_text())["device"], "cpu"
                )
                with self.assertRaises(FileExistsError):
                    entry.main(["train"])

    def test_baseline_rejects_hybrid_only_hyperparameters(self):
        with self.assertRaisesRegex(ValueError, "Unsupported Experiment 1"):
            load("entrypoint").run_baseline({"learning-rate": "0.1"}, "/in", "/out", [])

    def test_unknown_experiment_does_not_train(self):
        with tempfile.TemporaryDirectory() as temp:
            params = Path(temp) / "hyperparameters.json"
            params.write_text('{"experiment":"typo"}')
            with patch.dict("os.environ", {"DEEPCASE_HYPERPARAMETERS": str(params)}):
                with self.assertRaisesRegex(ValueError, "Unknown experiment"):
                    load("entrypoint").main(["train"])
