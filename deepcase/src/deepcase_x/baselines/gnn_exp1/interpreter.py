"""Phase 3 novelty interpreter (not the original attention/DBSCAN algorithm)."""

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from torch_geometric.loader import DataLoader


def representations(network, dataset, batch_size):
    """The same source/destination/pair representation used by the decoder."""
    network.eval()
    embeddings = []
    categories = []
    with torch.no_grad():
        for graph in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            graph = graph.to(next(network.parameters()).device)
            nodes = network.encode(graph)
            src, dst = graph.target_index
            embeddings.append(
                torch.cat([nodes[src], nodes[dst], graph.target_attr], dim=1)
                .cpu()
                .numpy()
            )
            categories.append(graph.y.cpu().numpy())
    return np.concatenate(embeddings), np.concatenate(categories)


def novelty_scores(
    reference, reference_categories, query, query_categories, neighbors=5
):
    """Distance to the kth pre-attack reference of the observed event category.

    Unlike DeepCASE this uses learned GRU/GNN embeddings, not optimized attention
    vectors or DBSCAN. Absent categories receive a fixed finite novelty score.
    """
    values = np.full(len(query), 1e6, dtype=np.float64)
    with threadpool_limits(limits=2):
        for category in np.unique(query_categories):
            known = reference[reference_categories == category]
            mask = query_categories == category
            if len(known):
                search = NearestNeighbors(
                    n_neighbors=min(neighbors, len(known)), algorithm="brute"
                )
                search.fit(known)
                distances = search.kneighbors(query[mask], return_distance=True)[0]
                values[mask] = distances[:, -1]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite context novelty")
    return values


def choose_threshold(labels, scores, far_cap):
    """Exact development sweep; equal scores always receive equal decisions."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if (
        not np.isfinite(scores).all()
        or not (labels == 1).any()
        or not (labels == 0).any()
    ):
        raise ValueError("Policy selection requires finite scores and both classes")
    thresholds = np.r_[np.nextafter(scores.min(), -np.inf), np.unique(scores)]
    positive = np.sort(scores[labels == 1])
    negative = np.sort(scores[labels == 0])
    tp = len(positive) - np.searchsorted(positive, thresholds, side="right")
    fp = len(negative) - np.searchsorted(negative, thresholds, side="right")
    fn = len(positive) - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    allowed = np.flatnonzero(fp / len(negative) <= far_cap)
    winner = max(allowed, key=lambda i: (f1[i], -fp[i], tp[i], thresholds[i]))
    return float(thresholds[winner])


class Interpreter:
    """Compare each event to training references of the same category."""

    def fit(self, network, train, batch_size=128):
        indices = np.sort(
            np.random.default_rng(7).choice(
                len(train), min(20000, len(train)), replace=False
            )
        )
        reference_data = torch.utils.data.Subset(train, indices.tolist())
        vectors, self.categories = representations(network, reference_data, batch_size)
        self.mean = vectors.mean(axis=0)
        self.scale = np.maximum(vectors.std(axis=0), 1e-6)
        self.reference = (vectors - self.mean) / self.scale
        return self

    def score(self, network, data, batch_size=128):
        vectors, categories = representations(network, data, batch_size)
        return novelty_scores(
            self.reference,
            self.categories,
            (vectors - self.mean) / self.scale,
            categories,
        )

    def calibrate(self, labels, scores):
        self.threshold = choose_threshold(labels, scores, far_cap=0.05)
        return self.threshold

    def predict(self, scores):
        return (np.asarray(scores) > self.threshold).astype(np.int8)
