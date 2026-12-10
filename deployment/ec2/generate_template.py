"""Generate the reusable EC2 review template from the checked-in bootstrap."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ref = lambda name: {'Ref': name}
sub = lambda value: {'Fn::Sub': value}
resources = {
    'Role': {'Type':'AWS::IAM::Role', 'Properties': {
        'AssumeRolePolicyDocument': {'Version':'2012-10-17', 'Statement':[
            {'Effect':'Allow','Principal':{'Service':'ec2.amazonaws.com'},'Action':'sts:AssumeRole'}]},
        'ManagedPolicyArns':[sub('arn:${AWS::Partition}:iam::aws:policy/AmazonSSMManagedInstanceCore')],
        'Policies':[{'PolicyName':'ReadReviewArtifacts','PolicyDocument':{'Version':'2012-10-17','Statement':[
            {'Effect':'Allow','Action':'s3:GetObject','Resource':[
                sub('arn:${AWS::Partition}:s3:::${ArtifactsBucket}/${ArtifactsKey}')]},
            {'Effect':'Allow','Action':'sagemaker:DescribeTrainingJob',
             'Resource':sub('arn:${AWS::Partition}:sagemaker:${AWS::Region}:${AWS::AccountId}:training-job/${TrainingJobName}')},
            {'Effect':'Allow','Action':'kms:Decrypt','Resource':ref('ArtifactsKmsKeyArn'),
             'Condition':{'StringEquals':{'kms:ViaService':sub('s3.${AWS::Region}.amazonaws.com'), 'kms:CallerAccount':ref('AWS::AccountId')}}},
            {'Effect':'Allow','Action':'ecr:GetAuthorizationToken','Resource':'*'},
            {'Effect':'Allow','Action':['ecr:BatchCheckLayerAvailability','ecr:GetDownloadUrlForLayer','ecr:BatchGetImage'],
             'Resource':sub('arn:${AWS::Partition}:ecr:${AWS::Region}:${AWS::AccountId}:repository/${RepositoryName}')}
        ]}}]}},
    'AnalysisPolicy':{'Type':'AWS::IAM::Policy','Condition':'HasAnalysis', 'Properties':{
        'PolicyName':'ReadExploratoryAnalysis','Roles':[ref('Role')],
        'PolicyDocument':{'Version':'2012-10-17','Statement':[
            {'Effect':'Allow','Action':'s3:GetObject','Resource':[
                sub('arn:${AWS::Partition}:s3:::${ArtifactsBucket}/${AnalysisPrefix}/event-review.json'),
                sub('arn:${AWS::Partition}:s3:::${ArtifactsBucket}/${AnalysisPrefix}/embedding-clusters.json')]}]}}},
    'Profile':{'Type':'AWS::IAM::InstanceProfile','Properties':{'Roles':[ref('Role')]}},
    'SecurityGroup':{'Type':'AWS::EC2::SecurityGroup','Properties':{
        'GroupDescription':'Review server: no inbound access; Session Manager only',
        'VpcId':ref('VpcId'), 'SecurityGroupIngress':[],
        'SecurityGroupEgress':[{'IpProtocol':'-1','CidrIp':'0.0.0.0/0'}]}},
    'Server':{'Type':'AWS::EC2::Instance',
        'CreationPolicy':{'ResourceSignal':{'Count':1,'Timeout':'PT20M'}},
        'Properties':{
            'ImageId':ref('AmiId'),'InstanceType':'t3.small',
            'IamInstanceProfile':ref('Profile'),
            'CreditSpecification':{'CPUCredits':'standard'},
            'MetadataOptions':{'HttpTokens':'required','HttpPutResponseHopLimit':1},
            'NetworkInterfaces':[{'DeviceIndex':'0','AssociatePublicIpAddress':True,
                'SubnetId':ref('SubnetId'),'GroupSet':[ref('SecurityGroup')]}],
            'BlockDeviceMappings':[{'DeviceName':'/dev/xvda','Ebs':{
                'VolumeSize':20,'VolumeType':'gp3','Encrypted':True,'DeleteOnTermination':True}}],
            'Tags':[{'Key':'Name','Value':sub('${AWS::StackName}-review')}],
            'UserData':{'Fn::Base64':sub((HERE/'bootstrap.sh').read_text().replace('# EXTRACT_REVIEW_SCRIPT', "cat > /opt/deepcase/extract_review.py <<'PYEXTRACT'\n" + (HERE/'extract_review.py').read_text() + '\nPYEXTRACT'))}
        }}
}
template = {
    'AWSTemplateFormatVersion':'2010-09-09',
    'Description':'Single DeepCASE Experiment 1 results server; Session Manager access, no inbound ports.',
    'Metadata':{'com.aws.cloudformation.Context':{'ref':['README.md'],
        'arch':'ECR review image + existing SageMaker archive in S3 -> EC2; browser access through SSM',
        'must':['No public application ingress','No training on this instance','Containers need no AWS credentials; IMDS hop limit 1 is deliberate']}},
    'Parameters':{
        'VpcId':{'Type':'AWS::EC2::VPC::Id'},
        'SubnetId':{'Type':'AWS::EC2::Subnet::Id'},
        'AmiId':{'Type':'AWS::SSM::Parameter::Value<AWS::EC2::Image::Id>',
                 'Default':'/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64'},
        'ArtifactsBucket':{'Type':'String','AllowedPattern':'[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]'},
        'ArtifactsKmsKeyArn':{'Type':'String','AllowedPattern':'arn:aws:kms:[a-z0-9-]+:[0-9]{12}:key/[a-zA-Z0-9-]+'},
        'AnalysisPrefix':{'Type':'String','Default':'','AllowedPattern':'[a-zA-Z0-9/_.-]*'},
        'ArtifactsKey':{'Type':'String','AllowedPattern':'[a-zA-Z0-9/_.-]+'},
        'TrainingJobName':{'Type':'String','AllowedPattern':'[a-zA-Z0-9](-*[a-zA-Z0-9])*','MaxLength':63},
        'RepositoryName':{'Type':'String','AllowedPattern':'[a-z0-9][a-z0-9._/-]*'},
        'ImageDigest':{'Type':'String','AllowedPattern':'sha256:[a-f0-9]{64}'},
    },
    'Conditions':{'HasAnalysis':{'Fn::Not':[{'Fn::Equals':[ref('AnalysisPrefix'),'']}]}},
    'Resources':resources,
    'Outputs':{'InstanceId':{'Description':'Target for the Session Manager tunnel','Value':ref('Server')}}
}
if __name__ == '__main__':
    (HERE/'review-stack.json').write_text(json.dumps(template,indent=2)+'\n')
