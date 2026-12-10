"""Write local CloudFormation parameters from .env; does not call AWS."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('experiments/runs/ec2-review/parameters.json'))
    args = parser.parse_args()
    keys = {'VpcId':'DEEPCASE_REVIEW_VPC_ID', 'SubnetId':'DEEPCASE_REVIEW_SUBNET_ID',
            'ArtifactsBucket':'DEEPCASE_S3_BUCKET','ArtifactsKmsKeyArn':'DEEPCASE_REVIEW_KMS_KEY_ARN','ArtifactsKey':'DEEPCASE_REVIEW_ARTIFACT_KEY','TrainingJobName':'DEEPCASE_REVIEW_RUN',
            'RepositoryName':'DEEPCASE_ECR_REPOSITORY','ImageDigest':'DEEPCASE_REVIEW_IMAGE_DIGEST'}
    if any(not os.environ.get(key) for key in keys.values()):
        parser.error('Load .env and set all DEEPCASE_REVIEW variables documented in README.md')
    import re
    if not re.fullmatch('sha256:[0-9a-f]{64}', os.environ['DEEPCASE_REVIEW_IMAGE_DIGEST']):
        parser.error('Set the review image digest returned by ECR')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump([{'ParameterKey':key,'ParameterValue':os.environ[value]} for key,value in keys.items()],stream,indent=2)
        stream.write('\n')
    print(f'Prepared {args.output}; no stack created.')


if __name__ == '__main__':
    main()
