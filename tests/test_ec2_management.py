"""No-network checks for the scoped EC2 lifecycle helper."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('manage_review',Path(__file__).resolve().parents[1]/'deployment/ec2/manage_review.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ManagementTest(unittest.TestCase):
    def instance(self, state='running', owner='stack-arn'):
        return {'InstanceId':'i-0123456789abcdef0','RootDeviceType':'ebs',
                'State':{'Name':state},'Tags':[{'Key':'aws:cloudformation:stack-id','Value':owner}]}

    def test_refuses_other_stack_instance(self):
        replies=[{'Stacks':[{'StackId':'stack-arn','Outputs':[{'OutputKey':'InstanceId','OutputValue':'i-0123456789abcdef0'}]}]},
                 {'Reservations':[{'Instances':[self.instance(owner='another-stack')]}]}]
        with patch.object(module,'aws',side_effect=replies):
            with self.assertRaises(ValueError):module.target('us-east-2','demo')

    def test_stop_is_idempotent_and_never_touches_s3(self):
        with patch.dict(os.environ,{'DEEPCASE_AWS_REGION':'us-east-2','DEEPCASE_REVIEW_STACK':'demo'}), \
             patch.object(module,'target',return_value=self.instance('stopped')), \
             patch.object(module,'aws') as aws, patch('sys.argv',['manage_review.py','stop']):
            module.main()
            aws.assert_not_called()

    def test_stop_only_selected_instance(self):
        with patch.dict(os.environ,{'DEEPCASE_AWS_REGION':'us-east-2','DEEPCASE_REVIEW_STACK':'demo'}), \
             patch.object(module,'target',return_value=self.instance()), \
             patch.object(module,'aws') as aws, patch('sys.argv',['manage_review.py','stop']):
            module.main()
            aws.assert_called_once_with('us-east-2','ec2','stop-instances','--instance-ids','i-0123456789abcdef0')

    def test_demo_requires_stop_not_terminate(self):
        with patch.dict(os.environ,{'DEEPCASE_AWS_REGION':'us-east-2','DEEPCASE_REVIEW_STACK':'demo'}), \
             patch.object(module,'target',return_value=self.instance()), \
             patch.object(module,'aws',return_value={'InstanceInitiatedShutdownBehavior':{'Value':'terminate'}}), \
             patch.object(module,'remote') as remote, patch('sys.argv',['manage_review.py','demo-start']):
            with self.assertRaises(ValueError):module.main()
            remote.assert_not_called()


if __name__=='__main__':unittest.main()
