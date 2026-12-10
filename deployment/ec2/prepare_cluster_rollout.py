"""Prepare review-only IAM update and SSM rollout requests; never call AWS."""
import argparse
import base64
import json
import os
import re
import shlex
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--instance',required=True)
    p.add_argument('--deployed-template',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('experiments/runs/ec2-review/cluster-rollout'))
    args=p.parse_args()
    env=os.environ
    required=['DEEPCASE_AWS_REGION','DEEPCASE_ECR_REPOSITORY_URI','DEEPCASE_REVIEW_NEXT_IMAGE_DIGEST',
              'DEEPCASE_S3_BUCKET','DEEPCASE_REVIEW_ANALYSIS_PREFIX']
    if any(not env.get(k) for k in required):p.error('Load .env and set the next image digest and analysis prefix')
    if not re.fullmatch(r'sha256:[a-f0-9]{64}',env['DEEPCASE_REVIEW_NEXT_IMAGE_DIGEST']):p.error('Invalid image digest')
    if not re.fullmatch(r'i-[a-f0-9]+',args.instance):p.error('Invalid instance ID')
    if not re.fullmatch(r'[a-zA-Z0-9/_.-]+',env['DEEPCASE_REVIEW_ANALYSIS_PREFIX']):p.error('Invalid S3 prefix')
    deployed=json.loads(args.deployed_template.read_text())
    if isinstance(deployed,str):deployed=json.loads(deployed)
    proposed=json.loads(Path(__file__).with_name('review-stack.json').read_text())
    for key,resource in deployed['Resources'].items():
        if key == 'AnalysisPolicy':continue
        if proposed['Resources'].get(key) != resource:
            p.error('Existing resource differs; review stack changes before rollout: '+key)
    args.output.mkdir(parents=True,exist_ok=False)
    # Preserve the deployed server/image/bootstrap values; only attach analysis read access.
    params=[dict(ParameterKey=k,UsePreviousValue=True) for k in
            ['VpcId','SubnetId','AmiId','ArtifactsBucket','ArtifactsKey','ArtifactsKmsKeyArn','TrainingJobName','RepositoryName','ImageDigest']]
    params.append(dict(ParameterKey='AnalysisPrefix',ParameterValue=env['DEEPCASE_REVIEW_ANALYSIS_PREFIX']))
    (args.output/'stack-parameters.json').write_text(json.dumps(params,indent=2)+'\n')
    script=base64.b64encode(Path(__file__).with_name('rollout_review.sh').read_bytes()).decode()
    image=env['DEEPCASE_ECR_REPOSITORY_URI']+'@'+env['DEEPCASE_REVIEW_NEXT_IMAGE_DIGEST']
    uri='s3://'+env['DEEPCASE_S3_BUCKET']+'/'+env['DEEPCASE_REVIEW_ANALYSIS_PREFIX'].rstrip('/')
    command="printf '%s' "+shlex.quote(script)+" | base64 -d > /tmp/deepcase-rollout.sh\nbash /tmp/deepcase-rollout.sh "+' '.join(map(shlex.quote,[env['DEEPCASE_AWS_REGION'],image,uri]))
    request=dict(DocumentName='AWS-RunShellScript',InstanceIds=[args.instance],
        Comment='Update DeepCASE review UI after candidate checks; restore previous container on failure',
        Parameters={'commands':[command],'executionTimeout':['900']},TimeoutSeconds=600)
    (args.output/'ssm-command.json').write_text(json.dumps(request,indent=2)+'\n')
    print(f'Prepared {args.output}; no cloud changes submitted.')


if __name__ == '__main__':main()
