"""Manage only the configured DeepCASE EC2 review server; never alter S3."""
import argparse
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def aws(region, *args):
    proc = subprocess.run(['aws', *args, '--region', region, '--output', 'json', '--no-cli-pager'],
                          capture_output=True, text=True, env=dict(os.environ,AWS_SDK_UA_APP_ID='AWSSkill-SageMaker'))
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip())
    return json.loads(proc.stdout) if proc.stdout.strip() else {}


def target(region, stack_name):
    stack = aws(region,'cloudformation','describe-stacks','--stack-name',stack_name)['Stacks'][0]
    ids = [o['OutputValue'] for o in stack.get('Outputs',[]) if o['OutputKey']=='InstanceId']
    if len(ids)!=1 or not re.fullmatch(r'i-[a-f0-9]+',ids[0]):
        raise ValueError('Stack must have exactly one InstanceId output')
    instance = aws(region,'ec2','describe-instances','--instance-ids',ids[0])['Reservations'][0]['Instances'][0]
    tags = {t['Key']:t['Value'] for t in instance.get('Tags',[])}
    if tags.get('aws:cloudformation:stack-id') != stack['StackId'] or instance['RootDeviceType']!='ebs':
        raise ValueError('Instance ownership or persistent root volume check failed')
    return instance


def remote(region, instance, command):
    request = dict(DocumentName='AWS-RunShellScript',InstanceIds=[instance],
                   Parameters={'commands':[command],'executionTimeout':['600']},TimeoutSeconds=300)
    result = aws(region,'ssm','send-command','--cli-input-json',json.dumps(request))
    command_id = result['Command']['CommandId']
    print('Command submitted:',command_id,flush=True)
    deadline = time.monotonic()+650
    while time.monotonic()<deadline:
        time.sleep(5)
        try:
            result=aws(region,'ssm','get-command-invocation','--command-id',command_id,'--instance-id',instance)
        except RuntimeError as exc:
            if 'InvocationDoesNotExist' in str(exc):continue
            raise
        if result['Status'] in ('Pending','InProgress','Delayed'):continue
        print(result.get('StandardOutputContent',''),flush=True)
        if result['Status']!='Success':
            raise RuntimeError(result['Status']+': '+result.get('StandardErrorContent',''))
        return
    raise TimeoutError('Command is still pending; inspect its ID before submitting again')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['status','start','stop','tunnel','demo-start','demo-stop','demo-status'])
    parser.add_argument('--minutes',type=int,default=120,help='Demo lifetime and EC2 auto-stop: 5–240 minutes')
    parser.add_argument('--wait',action='store_true',help='Wait for EC2 start/stop state (not application readiness)')
    args=parser.parse_args()
    region,stack=os.environ.get('DEEPCASE_AWS_REGION'),os.environ.get('DEEPCASE_REVIEW_STACK')
    if not region or not stack:parser.error('Load .env first')
    instance=target(region,stack);identifier=instance['InstanceId'];state=instance['State']['Name']
    print(f'Review server: {identifier}; state: {state}',flush=True)
    if args.action=='status':return
    if args.action in ('start','stop'):
        desired='running' if args.action=='start' else 'stopped'
        transition='pending' if args.action=='start' else 'stopping'
        if state==desired:print('Already '+desired);return
        if state!=transition:
            if state!=('stopped' if args.action=='start' else 'running'):
                raise ValueError('Wait for the current state transition before changing it')
            aws(region,'ec2',args.action+'-instances','--instance-ids',identifier)
            print(args.action.capitalize()+' requested. S3 unchanged.',flush=True)
        if args.wait:
            for _ in range(60):
                time.sleep(10)
                current=aws(region,'ec2','describe-instances','--instance-ids',identifier)['Reservations'][0]['Instances'][0]['State']['Name']
                if current==desired:print('Confirmed '+desired);return
            raise TimeoutError('State transition still pending; run status')
        return
    if state!='running':raise ValueError('Start the review server and wait for SSM connectivity first')
    if args.action=='tunnel':
        subprocess.run(['aws','ssm','start-session','--target',identifier,'--document-name','AWS-StartPortForwardingSession',
                        '--parameters','{"portNumber":["8000"],"localPortNumber":["8080"]}', '--region',region],check=True)
    elif args.action=='demo-status':
        remote(region,identifier,"systemctl is-active deepcase-demo-tunnel.service || true\njournalctl -u deepcase-demo-tunnel.service --since '-4 hours' --no-pager -o cat | grep -Eo 'https://[a-z0-9-]+\\.trycloudflare\\.com' | tail -1 || true\ncat /run/systemd/shutdown/scheduled 2>/dev/null || true")
    elif args.action=='demo-stop':
        remote(region,identifier,'systemctl stop deepcase-demo-tunnel.service deepcase-demo-proxy.service\necho "Public link closed. Existing EC2 auto-stop schedule is retained."')
    else:
        if not 5<=args.minutes<=240:parser.error('--minutes must be 5–240')
        behavior=aws(region,'ec2','describe-instance-attribute','--instance-id',identifier,'--attribute','instanceInitiatedShutdownBehavior')
        if behavior['InstanceInitiatedShutdownBehavior']['Value']!='stop':
            raise ValueError('OS shutdown must stop, not terminate, the instance')
        user,password=os.environ.get('DEEPCASE_DEMO_USER',''),os.environ.get('DEEPCASE_DEMO_PASSWORD','')
        if not re.fullmatch('[a-zA-Z0-9_-]{1,32}',user) or len(password)<20:
            parser.error('Set DEEPCASE_DEMO_USER and a random password of at least 20 characters in .env')
        hashed=subprocess.run(['openssl','passwd','-6','-stdin'],input=password+'\n',text=True,capture_output=True,check=True).stdout.strip()
        users=base64.b64encode((user+':'+hashed+'\n').encode()).decode()
        script=base64.b64encode((HERE/'demo_start.sh').read_bytes()).decode()
        command=f"install -d -m 755 /opt/deepcase/demo\nprintf '%s' '{users}' | base64 -d > /opt/deepcase/demo/users\nchmod 600 /opt/deepcase/demo/users\nprintf '%s' '{script}' | base64 -d > /opt/deepcase/demo/start.sh\nbash /opt/deepcase/demo/start.sh {args.minutes}"
        remote(region,identifier,command)


if __name__=='__main__':
    try:main()
    except (RuntimeError,ValueError,TimeoutError,subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
