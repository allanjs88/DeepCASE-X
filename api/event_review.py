"""Read saved Experiment 1 development decisions and causal graph exports."""
import json
import hashlib
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from api.training_results import read_training_results


@lru_cache(maxsize=1)
def load_export(path, mtime, size):
    data = json.loads(Path(path).read_text())
    if data['format_version'] != 1 or data['experiment'] != 'gnn-exp1':
        raise ValueError('Unsupported review format')
    if len({r['input_line'] for r in data['events']}) != len(data['events']):
        raise ValueError('Duplicate events')
    for row in data['events']:
        if str(row['input_line']) not in data['graphs']:
            raise ValueError('Missing event graph')
        expected = ('TP' if row['alert'] else 'FN') if row['redteam_match_for_evaluation'] else ('FP' if row['alert'] else 'TN')
        if row['outcome'] != expected:
            raise ValueError('Inconsistent outcome')
    return data


@lru_cache(maxsize=1)
def load_clusters(path, mtime, size, review_path, review_mtime, review_size):
    data = json.loads(Path(path).read_text())
    with Path(review_path).open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if data['format_version'] != 1 or data['experiment'] != 'gnn-exp1' or data['review_sha256'] != digest:
        raise ValueError('Cluster provenance mismatch')
    rows = data['assignments']
    if len({r['input_line'] for r in rows}) != len(rows):
        raise ValueError('Duplicate cluster assignments')
    if any(type(r['cluster_id']) is not int or r['cluster_id'] < -1 for r in rows):
        raise ValueError('Invalid cluster ID')
    return data


def router(directory):
    routes = APIRouter(prefix='/api/training')

    def read():
        path = directory() / 'event-review.json'
        try:
            stat = path.stat()
            data = load_export(str(path), stat.st_mtime_ns, stat.st_size)
            training = read_training_results(directory())
            if data['run'] != training['run']:
                raise ValueError('Run mismatch')
            counts = Counter(r['outcome'] for r in data['events'])
            if any(counts[k] != training['metrics'][k.lower()] for k in ('TP','FP','FN','TN')):
                raise ValueError('Decision counts mismatch')
            return data, training
        except (OSError, ValueError, KeyError, TypeError):
            raise HTTPException(503, 'Event review is missing or incompatible with this training run. Export its development events and graphs first.')

    @routes.get('/summary')
    def summary():
        data, training = read()
        m = training['metrics']
        return dict(events=len(data['events']), alerts=m['tp']+m['fp'],
                    precision=m['validation_precision'], recall=m['validation_recall'],
                    f1=m['validation_f1'], false_alert_rate=m['false_alert_rate'],
                    groups=[dict(id=k, label=label, count=m[k.lower()]) for k,label in
                            [('TP','Detected attacks'),('FN','Missed attacks'),('FP','False alerts'),('TN','Nonmatches without alerts')]],
                    note=training['note']+' Outcome groups are not learned clusters.')

    @routes.get('/events')
    def events(outcome: Literal['TP','FN','FP','TN'] | None = None,
               search: str = Query('', max_length=100), offset: int = Query(0, ge=0),
               limit: int = Query(25, ge=1, le=100)):
        data, _ = read()
        query = search.strip().lower()
        rows = [r for r in data['events'] if (not outcome or r['outcome']==outcome)
                and (not query or any(query in str(r[k]).lower() for k in
                                      ('source_user','source_computer','destination_computer','input_line')))]
        return dict(total=len(rows), items=rows[offset:offset+limit])

    @routes.get('/connections')
    def connections(outcome: Literal['TP','FN','FP','TN'] | None = None):
        data, _ = read()
        counts = Counter((r['source_computer'],r['destination_computer']) for r in data['events']
                         if not outcome or r['outcome']==outcome)
        return dict(items=[dict(source=a,destination=b,count=n) for (a,b),n in counts.most_common(8)])

    @routes.get('/graphs/{input_line}')
    def graph(input_line: int):
        data, _ = read()
        value = data['graphs'].get(str(input_line))
        if value is None:
            raise HTTPException(404, 'Event graph not found in this training run')
        return {**value, 'vocabulary':data['vocabulary']}

    def clustered():
        review, _ = read()
        path = directory() / 'embedding-clusters.json'
        review_path = directory() / 'event-review.json'
        try:
            stat, review_stat = path.stat(), review_path.stat()
            data = load_clusters(str(path), stat.st_mtime_ns, stat.st_size,
                                 str(review_path), review_stat.st_mtime_ns, review_stat.st_size)
            if data['run'] != review['run'] or data['model_sha256'] != review['model_sha256']:
                raise ValueError('Cluster model/run mismatch')
            assignments = {r['input_line']:r['cluster_id'] for r in data['assignments']}
            if set(assignments) != {r['input_line'] for r in review['events']}:
                raise ValueError('Cluster event set mismatch')
            return data, [{**r, 'cluster_id':assignments[r['input_line']]} for r in review['events']]
        except (OSError, ValueError, KeyError, TypeError):
            raise HTTPException(503, 'Exploratory clusters are missing or incompatible with this event export.')

    @routes.get('/clusters')
    def clusters():
        data, rows = clustered()
        groups = {}
        for row in rows:
            group = groups.setdefault(row['cluster_id'], dict(id=row['cluster_id'],count=0,alerts=0,redteam_matches=0,categories=set()))
            group['count'] += 1
            group['alerts'] += row['alert']
            group['redteam_matches'] += row['redteam_match_for_evaluation']
            group['categories'].add(row['event_category_id'])
        for group in groups.values():
            group['categories'] = sorted(group['categories'])
        return {**{k:data[k] for k in ('run','method','min_samples','eps_quantile','scaling','distance','category_parameters','note')},
                'events':len(rows), 'cluster_count':sum(k>=0 for k in groups),
                'noise':groups.get(-1,{}).get('count',0),
                'groups':sorted(groups.values(),key=lambda g:(g['id']<0,-g['count'],g['id']))}

    @routes.get('/clusters/{cluster_id}/events')
    def cluster_events(cluster_id: int, search: str = Query('',max_length=100),
                       offset: int = Query(0,ge=0),limit: int = Query(25,ge=1,le=100)):
        _, rows = clustered()
        rows = [r for r in rows if r['cluster_id']==cluster_id]
        if not rows:
            raise HTTPException(404, 'Cluster not found')
        query = search.strip().lower()
        filtered = [r for r in rows if not query or any(query in str(r[k]).lower() for k in
                    ('source_user','source_computer','destination_computer','input_line'))]
        counts = Counter((r['source_computer'],r['destination_computer']) for r in rows)
        return dict(total=len(filtered),items=filtered[offset:offset+limit],
                    connections=[dict(source=a,destination=b,count=n) for (a,b),n in counts.most_common(8)])

    return routes
