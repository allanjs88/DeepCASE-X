"""Graph-aware initialization of the original attention/event decoders."""

import torch
from torch import nn
from torch.nn import functional as F

from .graph_encoder import ContextBuilder as GraphEncoder
from ..vendor.original.context_builder.decoders import DecoderAttention, DecoderEvent


class HybridContextBuilder(nn.Module):
    def __init__(self, features, hidden=64, context=10):
        super().__init__()
        self.features = features
        self.context = context
        self.graph_encoder = GraphEncoder(features, hidden_size=hidden, gnn_layers=2)
        del self.graph_encoder.event_head  # Prediction now goes through attention.
        self.pair_projection = nn.Linear(2 * hidden + 4, hidden)
        self.decoder_attention = DecoderAttention(
            nn.Embedding(features, hidden), hidden, context
        )
        self.decoder_event = DecoderEvent(features, features)

    def attention_inputs(self, graph):
        nodes = self.graph_encoder.encode(graph)
        source, destination = graph.target_index
        pair = torch.cat([nodes[source], nodes[destination], graph.target_attr], dim=1)
        hidden = torch.tanh(self.pair_projection(pair)).unsqueeze(0)
        previous = torch.zeros((len(source), 1), dtype=torch.long, device=nodes.device)
        attention, _ = self.decoder_attention(hidden, previous)
        tokens = graph.sequence[source]
        one_hot = F.one_hot(tokens, self.features).float()
        return tokens, one_hot, attention

    def forward(self, graph):
        _, one_hot, attention = self.attention_inputs(graph)
        return self.decoder_event(one_hot, attention)

    def optimized_attention(self, graph, iterations=100):
        """Original query optimization math, without deduplicating graph histories.

        Two identical source sequences may have different neighbors. We retain
        both graph instances. Only attention variables change during this query.
        """
        self.eval()
        with torch.no_grad():
            tokens, one_hot, initial = self.attention_inputs(graph)
            before = self.decoder_event(one_hot, initial).exp()
        target = graph.y
        variable = initial.detach().clone().requires_grad_(True)
        optimizer = torch.optim.Adam([variable], lr=0.1)
        # Freeze model parameters, but keep differentiation through decoder to attention.
        flags = [p.requires_grad for p in self.parameters()]
        for p in self.parameters():
            p.requires_grad_(False)
        try:
            for iteration in range(iterations):
                optimizer.zero_grad(set_to_none=True)
                attention = variable.softmax(1) if iteration > 0 else variable
                loss = F.nll_loss(self.decoder_event(one_hot, attention), target)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                candidate = variable.softmax(1) if iterations else variable
                after = self.decoder_event(one_hot, candidate).exp()
                indices = torch.arange(len(target), device=target.device)
                improve = after[indices, target] > before[indices, target]
                attention = torch.where(improve[:, None], candidate, initial)
                confidence = self.decoder_event(one_hot, attention).exp()[
                    indices, target
                ]
        finally:
            for p, flag in zip(self.parameters(), flags):
                p.requires_grad_(flag)
        return tokens.detach(), attention.detach(), confidence.detach()
