"""Prepare independent EC2 training and review stacks offline."""
import argparse
import copy
import json
import os
import re
import uuid
from pathlib import Path

from generate_template import HERE, sub, template

AMI = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-amazon-linux-2023/latest/ami-id"


def stack(training, mode, cpu=False):
    doc = copy.deepcopy(template)
    del doc["Metadata"]
    doc["Description"] = "DeepCASE EC2 Experiment 1 " + ("training" if training else "review")
    resources = doc["Resources"]
    server = resources["Server"]
    props = server["Properties"]
    params = doc["Parameters"]
    policy = resources["Role"]["Properties"]["Policies"][0]
    statements = policy["PolicyDocument"]["Statement"]
    statements[:] = [s for s in statements if s["Action"] != "sagemaker:DescribeTrainingJob"]
    archive = "arn:${AWS::Partition}:s3:::${ArtifactsBucket}/${ArtifactsKey}"
    objects = [sub(archive), sub(archive + ".json")]
    read = next(s for s in statements if s["Action"] == "s3:GetObject")
    if training:
        del doc["Conditions"], resources["AnalysisPolicy"], params["AnalysisPrefix"]
        params["GraphsKey"] = params["ArtifactsKey"].copy()
        params["Mode"] = {"Type":"String", "AllowedValues":[mode]}
        device = "cpu" if cpu else "cuda"
        params["Device"] = {"Type":"String", "Default":device, "AllowedValues":[device]}
        if not cpu:
            params["AmiId"]["Default"] = AMI
        policy["PolicyName"] = "TrainExperiment"
        read["Resource"] = [sub("arn:${AWS::Partition}:s3:::${ArtifactsBucket}/${GraphsKey}")]
        statements.append({"Effect":"Allow", "Action":"s3:PutObject", "Resource":objects})
        kms = next(s for s in statements if s["Action"] == "kms:Decrypt")
        kms["Action"] = ["kms:Decrypt", "kms:GenerateDataKey"]
        del props["CreditSpecification"], server["CreationPolicy"]
        props["InstanceType"] = "m7i-flex.large" if cpu else "g5.xlarge"
        props["BlockDeviceMappings"][0]["Ebs"]["VolumeSize"] = 30 if cpu else 150
        props["Tags"] = [{"Key":"Name","Value":sub("${AWS::StackName}-" + device)}]
        props["UserData"] = {"Fn::Base64":sub((HERE/"train.sh").read_text())}
    else:
        read["Resource"] = objects
        data = props["UserData"]["Fn::Base64"]
        script = data["Fn::Sub"]
        start = script.index("aws sagemaker describe-training-job")
        end = script.index("cat > /opt/deepcase/extract_review.py")
        data["Fn::Sub"] = script[:start] + """cd /opt/deepcase
aws s3 cp 's3://${ArtifactsBucket}/${ArtifactsKey}.json' job.json
aws s3 cp 's3://${ArtifactsBucket}/${ArtifactsKey}' model.tar.gz --no-progress
python3 - <<'CHECK'
import hashlib, json
job = json.load(open('job.json'))
if job['Source'] != 'EC2' or job['Mode'] != 'full' or job['TrainingJobName'] != '${TrainingJobName}':
    raise ValueError('Expected the selected full EC2 run')
with open('model.tar.gz','rb') as archive:
    if hashlib.sha256(archive.read()).hexdigest() != job['SHA256']:
        raise ValueError('Archive checksum mismatch')
CHECK
""" + script[end:]
    return doc


def prepare(env, mode, output, cpu=False):
    def get(key):
        return env["DEEPCASE_" + key]
    bucket = get("S3_BUCKET")
    def key(name):
        prefix = "s3://" + bucket + "/"
        uri = get(name)
        if not uri.startswith(prefix):
            raise ValueError("Expected project bucket for " + name)
        return uri[len(prefix):].rstrip("/")
    run = "ec2-exp1-" + mode + "-" + uuid.uuid4().hex[:12]
    values = dict(VpcId=get("REVIEW_VPC_ID"), SubnetId=get("REVIEW_SUBNET_ID"),
                  ArtifactsBucket=bucket, ArtifactsKmsKeyArn=get("REVIEW_KMS_KEY_ARN"),
                  RepositoryName=get("ECR_REPOSITORY"), TrainingJobName=run,
                  ArtifactsKey=key("S3_OUTPUT_URI") + "/" + run + "/model.tar.gz")
    files = {}
    for name in (["train", "review"] if mode == "full" else ["train"]):
        training = name == "train"
        doc = stack(training, mode, cpu)
        args = dict(values, ImageDigest=get("IMAGE_DIGEST" if training else "REVIEW_IMAGE_DIGEST"))
        if training:
            args.update(Mode=mode, GraphsKey=key("S3_GRAPHS_URI") + "/graphs.pt")
        for field, value in args.items():
            if not re.fullmatch(doc["Parameters"][field].get("AllowedPattern", ".+"), value):
                raise ValueError("Invalid " + field)
        files[name] = doc
        files[name+"-params"] = [dict(ParameterKey=k, ParameterValue=v) for k,v in args.items()]
    output.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (output/(name+".json")).write_text(json.dumps(data, indent=2)+"\n")
    print(run, "prepared offline in", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke","full"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    prepare(os.environ, args.mode, args.output, args.cpu)
