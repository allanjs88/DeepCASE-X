import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from api import main
from api.event_review import load_export


class EventReviewTest(unittest.TestCase):
    def test_scoped_graph_filter_and_mismatched_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metrics = dict(validation_precision=1,validation_recall=1,validation_f1=1,
                false_alert_rate=0,threshold=2,tp=1,fp=0,fn=0,tn=0,best_epoch=1,
                history=[dict(epoch=1,training_nll=2,validation_nll=1)],smoke_run=False,
                device='cuda',batch_size=128)
            (root/'metrics.json').write_text(json.dumps(metrics))
            data=dict(format_version=1,experiment='gnn-exp1',run=root.name,vocabulary={'2':'logon'},
                events=[dict(input_line=42,source_user='U1',source_computer='A',destination_computer='B',
                             alert=1,redteam_match_for_evaluation=1,outcome='TP')],
                model_sha256='model-hash', graphs={'42':dict(input_line=42,nodes=[],edges=[])})
            file = root/'event-review.json'
            file.write_text(json.dumps(data))
            clusters=dict(format_version=1,experiment='gnn-exp1',run=root.name,
                model_sha256='model-hash',review_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                assignments=[dict(input_line=42,cluster_id=0)], method='DBSCAN',
                min_samples=5,eps_quantile=.9,scaling='saved',distance='euclidean',
                category_parameters=[],note='exploratory')
            data['events'][0]['event_category_id']=2
            file.write_text(json.dumps(data))
            clusters['review_sha256']=hashlib.sha256(file.read_bytes()).hexdigest()
            (root/'embedding-clusters.json').write_text(json.dumps(clusters))
            with patch.object(main,'TRAINING',root),TestClient(main.app) as client:
                self.assertEqual(client.get('/api/training/summary').json()['events'],1)
                self.assertEqual(client.get('/api/training/clusters').json()['cluster_count'],1)
                self.assertEqual(client.get('/api/training/clusters/0/events').json()['total'],1)
                self.assertEqual(client.get('/api/training/clusters/99/events').status_code,404)
                self.assertEqual(client.get('/api/training/clusters/0/events?search=missing').json()['total'],0)
                self.assertEqual(client.get('/api/training/events?outcome=FN').json()['total'],0)
                self.assertEqual(client.get('/api/training/events?search=u1').json()['total'],1)
                self.assertEqual(client.get('/api/training/events?limit=101').status_code,422)
                self.assertEqual(client.get('/api/training/graphs/42').json()['vocabulary'],{'2':'logon'})
                self.assertEqual(client.get('/api/training/graphs/43').status_code,404)
                data['run']='wrong-run'
                file.write_text(json.dumps(data));load_export.cache_clear()
                self.assertEqual(client.get('/api/training/summary').status_code,503)
                self.assertEqual(client.get('/api/training/clusters').status_code,503)
                file.unlink()
                self.assertEqual(client.get('/api/training/graphs/42').status_code,503)
