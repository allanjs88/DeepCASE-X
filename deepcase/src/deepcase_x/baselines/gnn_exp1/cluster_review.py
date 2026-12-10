"""Exploratory DBSCAN of frozen Experiment 1 embeddings, separate from alerts."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from ...device import resolve_device
from ...preprocessing.dataset import GraphDataset
from .context_builder import ContextBuilder
from .evaluate import DEVELOPMENT_END
from .export_review import sha256
from .interpreter import representations


def group_embeddings(vectors, categories, min_samples=5, quantile=0.9):
    if min_samples < 2 or not 0 < quantile <= 1:
        raise ValueError('Invalid clustering parameters')
    if not np.isfinite(vectors).all():
        raise ValueError('Non-finite embeddings')
    ids = np.full(len(vectors), -1, dtype=int)
    parameters, next_id = [], 0
    with threadpool_limits(limits=2):
        for category in sorted(np.unique(categories).tolist()):
            indices = np.flatnonzero(categories == category)
            points = vectors[indices]
            eps = None
            if len(indices) >= min_samples:
                # Explicit query includes each point itself, matching DBSCAN min_samples.
                neighbors = NearestNeighbors(n_neighbors=min_samples, algorithm='brute').fit(points)
                distances = neighbors.kneighbors(points, return_distance=True)[0][:, -1]
                eps = max(float(np.quantile(distances, quantile)), 1e-6)
                labels = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean').fit_predict(points)
                for label in sorted(set(labels) - {-1}):
                    ids[indices[labels == label]] = next_id
                    next_id += 1
            parameters.append(dict(category=int(category), events=len(indices), eps=eps))
    return ids, parameters


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=('auto','cpu','cuda'), default='auto')
    p.add_argument('--min-samples', type=int, default=5)
    p.add_argument('--eps-quantile', type=float, default=0.9)
    args = p.parse_args()
    if args.output.exists():
        p.error('Output exists; choose a fresh filename')
    review_path = args.run/'event-review.json'
    review = json.loads(review_path.read_text())
    for key,path in [('model_sha256',args.run/'model.pt'),('cache_sha256',args.cache),
                     ('validation_sha256',args.run/'validation.npz')]:
        if sha256(path) != review[key]:
            raise ValueError('Review provenance mismatch: '+key)
    torch.set_num_threads(2)
    checkpoint = torch.load(args.run/'model.pt', map_location='cpu', weights_only=False)
    cache = torch.load(args.cache, map_location='cpu', weights_only=False)
    if checkpoint['vocabulary'] != cache['vocabulary']:
        raise ValueError('Vocabulary mismatch')
    indices = [i for i,r in enumerate(cache['records']) if int(r['timestamp']) <= DEVELOPMENT_END]
    records = [cache['records'][i] for i in indices]
    if [int(r['input_line']) for r in records] != [r['input_line'] for r in review['events']]:
        raise ValueError('Event order mismatch')
    config = checkpoint['config']
    network = ContextBuilder(len(checkpoint['vocabulary']), hidden_size=config['hidden'],gnn_layers=config['layers'])
    network.load_state_dict(checkpoint['state_dict'])
    network.to(resolve_device(args.device))
    vectors, categories = representations(network, GraphDataset([cache['test'][i] for i in indices],config['context']),128)
    with np.load(args.run/'interpreter.npz',allow_pickle=False) as saved:
        # Use the saved training-reference normalization; no refitting or threshold tuning.
        vectors = (vectors-saved['mean'])/saved['scale']
    ids, parameters = group_embeddings(vectors,categories,args.min_samples,args.eps_quantile)
    result = dict(format_version=1, experiment='gnn-exp1', run=review['run'],
        review_sha256=sha256(review_path), model_sha256=review['model_sha256'],
        interpreter_sha256=sha256(args.run/'interpreter.npz'),
        method='Exploratory DBSCAN on frozen GRU/GraphSAGE embeddings',
        min_samples=args.min_samples, eps_quantile=args.eps_quantile,
        scaling='Saved training-reference mean and standard deviation',
        distance='Euclidean; separate partitions by observed event category',
        category_parameters=parameters, device=str(next(network.parameters()).device),
        assignments=[dict(input_line=r['input_line'],cluster_id=int(c)) for r,c in zip(review['events'],ids)],
        note='Exploratory grouping, not the original alert interpreter or hybrid attention/DBSCAN. Labels and alert scores do not determine membership. Cluster IDs are local to this analysis; -1 means noise or too few same-category events. No SOC tags have been assigned.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps(dict(events=len(ids),clusters=len(set(ids)-{-1}),noise=int((ids==-1).sum()),output=str(args.output))))


if __name__ == '__main__':
    main()
