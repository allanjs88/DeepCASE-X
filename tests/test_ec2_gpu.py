import json
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"deployment/ec2"))
from prepare_gpu import stack
from extract_review import extract
sys.path.pop(0)


class GPUReview(unittest.TestCase):
    def test_templates(self):
        for training, mode in [(True,"smoke"), (True,"full"), (False,"full")]:
            doc = stack(training, mode)
            server = doc["Resources"]["Server"]["Properties"]
            script = server["UserData"]["Fn::Base64"]["Fn::Sub"]
            self.assertNotIn("sagemaker:", json.dumps(doc).lower())
            self.assertNotIn("aws sagemaker", script)
            for var in re.findall(r"\$\{([^}]+)\}", script):
                self.assertTrue(var.startswith("AWS::") or var in doc["Parameters"], var)
            subprocess.run(["bash","-n"], input=script, text=True, check=True)
            if training:
                self.assertIn("shutdown -h +45", script)
                self.assertEqual(doc["Parameters"]["Device"]["Default"], "cuda")
                self.assertEqual(doc["Parameters"]["Mode"]["AllowedValues"], [mode])

    def test_cpu_smoke(self):
        doc = stack(True, "smoke", cpu=True)
        server = doc["Resources"]["Server"]["Properties"]
        self.assertEqual(server["InstanceType"], "m7i-flex.large")
        self.assertEqual(doc["Parameters"]["Device"]["AllowedValues"], ["cpu"])
        self.assertNotIn("gpu", doc["Parameters"]["AmiId"]["Default"])
        self.assertEqual(server["BlockDeviceMappings"][0]["Ebs"]["VolumeSize"], 30)
        full = stack(True, "full", cpu=True)
        self.assertEqual(full["Parameters"]["Mode"]["AllowedValues"], ["full"])
        self.assertEqual(full["Parameters"]["Device"]["AllowedValues"], ["cpu"])
        self.assertEqual(full["Resources"]["Server"]["Properties"]["InstanceType"], "m7i-flex.large")

    def test_full_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"metrics.json").write_text('{"smoke_run": false}')
            (root/"results.png").write_bytes(b"test")
            (root/"model.pt").write_bytes(b"private")
            with tarfile.open(root/"model.tar.gz","w:gz") as archive:
                for file in ["metrics.json","results.png","model.pt"]:
                    archive.add(root/file, "./"+file)
            (root/"job.json").write_text(json.dumps(dict(Source="EC2",TrainingJobStatus="Completed")))
            extract(root/"model.tar.gz",root/"job.json",root/"display")
            self.assertFalse((root/"display/model.pt").exists())
            self.assertEqual(json.loads((root/"display/job-description.json").read_text())["Source"],"EC2")
