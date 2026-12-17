import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from api import main


class TrainingResultsTest(unittest.TestCase):
    def test_exp1_readiness_and_results_without_hybrid_or_predictions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            metrics = dict(validation_precision=0.5, validation_recall=1,
                           validation_f1=2/3, false_alert_rate=0.5, threshold=4,
                           tp=1, fp=1, fn=0, tn=1, best_epoch=1,
                           history=[dict(epoch=1, training_nll=2, validation_nll=1)],
                           smoke_run=False, device='cuda', batch_size=128)
            (root/'metrics.json').write_text(json.dumps(metrics))
            (root/'job-description.json').write_text(json.dumps({
                'TrainingJobStatus':'Completed', 'TrainingTimeInSeconds':193,
                'BillableTimeInSeconds':193, 'RoleArn':'private-role',
                'Environment':{'PRIVATE':'secret'}}))
            with patch.object(main, 'TRAINING', root), patch.object(main, 'REVIEW_MODE', 'exp1'), TestClient(main.app) as client:
                self.assertEqual(client.get('/api/ready').status_code, 200)
                response = client.get('/api/training')
                self.assertEqual(response.json()['metrics']['tp'], 1)
                self.assertEqual(response.json()['source'], 'SageMaker')
                self.assertNotIn('private-role', response.text)
                self.assertNotIn('secret', response.text)
                (root/'job-description.json').write_text(json.dumps({'Source':'EC2','TrainingJobStatus':'Completed'}))
                ec2 = client.get('/api/training').json()
                self.assertEqual(ec2['source'], 'EC2')
                self.assertIsNone(ec2['billable_seconds'])
                self.assertEqual(client.get('/api/training/plot').status_code, 404)
                (root/'metrics.json').write_text('{broken')
                self.assertEqual(client.get('/api/training').status_code, 503)
                self.assertEqual(client.get('/api/ready').status_code, 503)
                (root/'metrics.json').unlink()
                self.assertEqual(client.get('/api/training').status_code, 503)
