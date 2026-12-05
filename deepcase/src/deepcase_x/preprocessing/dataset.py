"""Load prepared causal graphs and crop host histories without changing the cache."""

import copy

import torch


class GraphDataset(torch.utils.data.Dataset):
    """Take the most recent context tokens, preserving right-side padding."""

    def __init__(self, graphs, context):
        self.graphs = graphs
        self.context = context

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, position):
        original = self.graphs[position]
        graph = copy.copy(original)
        if self.context < original.sequence.shape[1]:
            indices = (original.lengths - self.context).clamp_min(0)[
                :, None
            ] + torch.arange(self.context)
            graph.sequence = original.sequence.gather(1, indices)
            graph.lengths = original.lengths.clamp_max(self.context)
        graph.sample_position = torch.tensor([position], dtype=torch.long)
        return graph


def load_data(path, development_end=1072594):
    # Load only a trusted local cache: it contains PyG graph objects.
    cache = torch.load(path, map_location="cpu", weights_only=False)
    train = GraphDataset([g for _, _, g in cache["fit"]], 10)
    calibration = GraphDataset([g for _, _, g in cache["calibration"]], 10)
    development = [
        i for i, r in enumerate(cache["records"]) if int(r["timestamp"]) <= development_end
    ]
    validation = GraphDataset([cache["test"][i] for i in development], 10)
    labels = [
        int(cache["records"][i]["redteam_match_for_evaluation"]) for i in development
    ]
    return train, calibration, validation, labels, cache["vocabulary"]
