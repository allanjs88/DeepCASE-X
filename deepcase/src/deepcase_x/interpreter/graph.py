"""Graph-ID adapter; original clustering and vectorization remain unchanged."""

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from ..vendor.original.interpreter.interpreter import Interpreter as OriginalInterpreter


class GraphInterpreter(OriginalInterpreter):
    def __init__(self, model, dataset, eps=0.1, min_samples=5, threshold=0.2):
        super().__init__(model, model.features, eps, min_samples, threshold)
        self.dataset = dataset

    def attended_context(
        self, X, y, threshold=0.2, iterations=100, batch_size=128, verbose=False
    ):
        # X contains unique dataset row IDs, not event tokens. This prevents the
        # original interpreter from merging identical sequences on different graphs.
        selected = torch.utils.data.Subset(self.dataset, X.reshape(-1).tolist())
        tokens, attention, confidence = [], [], []
        for graph in DataLoader(selected, batch_size=batch_size, shuffle=False):
            graph = graph.to(next(self.context_builder.parameters()).device)
            t, a, c = self.context_builder.optimized_attention(graph, iterations)
            tokens.append(t.cpu())
            attention.append(a.cpu())
            confidence.append(c.cpu())
        self.last_tokens = torch.cat(tokens)
        self.last_attention = torch.cat(attention)
        self.last_confidence = torch.cat(confidence)
        mask = self.last_confidence >= threshold
        vectors = self.vectorize(
            self.last_tokens[mask], self.last_attention[mask], self.features
        )
        return np.round(vectors, 4), mask
