import copy
import unittest

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from deepcase_x.preprocessing.dataset import GraphDataset
from deepcase_x.interpreter.graph import GraphInterpreter
from deepcase_x.context_builder.model import HybridContextBuilder
from deepcase_x.vendor.original.interpreter.interpreter import Interpreter as OriginalInterpreter


def graph():
    return Data(
        num_nodes=2,
        sequence=torch.tensor(
            [[2, 3, 2, 0, 0, 0, 0, 0, 0, 0], [3, 2, 0, 0, 0, 0, 0, 0, 0, 0]]
        ),
        lengths=torch.tensor([3, 2]),
        x=torch.zeros(2, 4),
        edge_index=torch.tensor([[0], [1]]),
        target_index=torch.tensor([[0], [1]]),
        target_attr=torch.zeros(1, 4),
        y=torch.tensor([2]),
    )


class HybridTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.model = HybridContextBuilder(4)
        self.model.eval()

    def test_graph_information_changes_attention(self):
        a = graph()
        b = copy.deepcopy(a)
        b.x[1] = 20
        b.target_attr[:] = 3
        batch = Batch.from_data_list([a, b])
        _, _, attention = self.model.attention_inputs(batch)
        self.assertFalse(torch.allclose(attention[0], attention[1]))
        self.assertTrue(torch.allclose(attention.sum(1), torch.ones(2)))

    def test_query_keeps_weights_fixed_and_improves_confidence(self):
        batch = Batch.from_data_list([graph(), graph()])
        before = copy.deepcopy(self.model.state_dict())
        with torch.no_grad():
            initial = self.model(batch).exp()[:, 2]
        _, attention, confidence = self.model.optimized_attention(batch, 5)
        self.assertTrue(torch.all(confidence >= initial - 1e-6))
        self.assertTrue(torch.allclose(attention.sum(1), torch.ones(2)))
        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))

    def test_original_dbscan_groups_and_unclustered(self):
        dataset = GraphDataset([graph() for _ in range(6)], 10)
        interpreter = GraphInterpreter(
            self.model, dataset, eps=0.1, min_samples=2, threshold=0
        )
        self.assertIs(GraphInterpreter.cluster, OriginalInterpreter.cluster)
        ids = torch.arange(6).reshape(-1, 1)
        y = torch.full((6, 1), 2)
        clusters = interpreter.cluster(ids, y, iterations=0, batch_size=6)
        self.assertEqual(len(set(clusters.tolist())), 1)
        self.assertGreaterEqual(clusters[0], 0)
        interpreter.threshold = 1.0
        self.assertTrue(
            np.all(interpreter.cluster(ids, y, iterations=0, batch_size=6) == -1)
        )


if __name__ == "__main__":
    unittest.main()
