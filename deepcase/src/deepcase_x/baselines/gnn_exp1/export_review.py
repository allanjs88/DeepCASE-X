"""Join saved development decisions to their causal input graphs; no retraining."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ...evaluation.export_graphs import graph_view
from ...preprocessing.dataset import GraphDataset
from .evaluate import DEVELOPMENT_END


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def export_review(run, cache_path, output):
    run, cache_path, output = map(Path, (run, cache_path, output))
    if output.exists():
        raise FileExistsError(output)
    # Both files must come from the trusted experiment, not arbitrary user uploads.
    cache = torch.load(cache_path, map_location='cpu', weights_only=False)
    model = torch.load(run/'model.pt', map_location='cpu', weights_only=False)
    if cache['vocabulary'] != model['vocabulary']:
        raise ValueError('Model/cache vocabulary mismatch')
    indices = [i for i, r in enumerate(cache['records']) if int(r['timestamp']) <= DEVELOPMENT_END]
    records = [cache['records'][i] for i in indices]
    dataset = GraphDataset([cache['test'][i] for i in indices], model['config']['context'])
    with np.load(run/'validation.npz', allow_pickle=False) as saved:
        labels, scores, predictions = (saved[k].copy() for k in ('labels','scores','predictions'))
    if any(a.ndim != 1 or len(a) != len(records) for a in (labels,scores,predictions)):
        raise ValueError('Saved decisions do not match the development set')
    expected = np.array([int(r['redteam_match_for_evaluation']) for r in records])
    if not np.array_equal(labels, expected) or not np.isfinite(scores).all():
        raise ValueError('Label/order mismatch or non-finite scores')
    metrics = json.loads((run/'metrics.json').read_text())
    if not np.array_equal(predictions, scores > metrics['threshold']):
        raise ValueError('Saved decisions disagree with the frozen threshold')
    events, graphs = [], {}
    for i, record in enumerate(records):
        graph = dataset[i]
        if int(graph.y.item()) != int(record['event_category_id']):
            raise ValueError('Graph target does not match event metadata')
        label, alert = int(labels[i]), int(predictions[i])
        event = {k:record[k] for k in ('input_line','timestamp','source_user','source_computer',
                                     'destination_computer','event_category_id')}
        for k in ('input_line','timestamp','event_category_id'):
            event[k] = int(event[k])
        event.update(redteam_match_for_evaluation=label, alert=alert,
                     novelty_score=float(scores[i]), outcome=('TP' if alert else 'FN') if label else ('FP' if alert else 'TN'))
        events.append(event)
        key = str(event['input_line'])
        if key in graphs:
            raise ValueError('Duplicate input row')
        graphs[key] = graph_view(graph, event, model['config']['context'])
    for outcome in ('TP','FP','FN','TN'):
        if sum(e['outcome']==outcome for e in events) != metrics[outcome.lower()]:
            raise ValueError('Review counts differ from training metrics')
    result = dict(format_version=1, experiment='gnn-exp1', run=run.name,
                  model_sha256=sha256(run/'model.pt'), cache_sha256=sha256(cache_path),
                  validation_sha256=sha256(run/'validation.npz'),
                  note='Development threshold-tuning events. Outcome groups are not learned clusters.',
                  events=events, graphs=graphs,
                  vocabulary={str(v):k for k,v in cache['vocabulary'].items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(result,stream,separators=(',', ':'),allow_nan=False)
    print(f'Exported {len(events)} development events and exact graph views to {output}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    export_review(args.run, args.cache, args.output)


if __name__ == '__main__':
    main()
