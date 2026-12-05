"""Build a small causal host graph for one authentication event.

Copied from Phase 2's RollingGraph to preserve Phase 3 graph semantics.
"""

import math
from collections import Counter, defaultdict, deque

import torch
from torch_geometric.data import Data

WINDOW_SECONDS = 300


class RollingGraph:
    """Bounded 300-second causal host graph used to snapshot selected events."""

    def __init__(self, max_length=10, max_neighbors=4, max_edges=64):
        self.max_length = max_length
        self.max_neighbors = max_neighbors
        self.max_edges = max_edges
        self.active = deque()
        self.history = defaultdict(lambda: deque(maxlen=max_length))
        self.pairs = {}
        self.out_count = Counter()
        self.in_count = Counter()
        self.out_neighbors = defaultdict(set)
        self.in_neighbors = defaultdict(set)

    def clear(self):
        """Start a disjoint time range with no events before its left edge."""
        self.active.clear()
        self.history.clear()
        self.pairs.clear()
        self.out_count.clear()
        self.in_count.clear()
        self.out_neighbors.clear()
        self.in_neighbors.clear()

    def expire(self, timestamp):
        while self.active and timestamp - self.active[0][0] > WINDOW_SECONDS:
            _t, source, destination, user, result = self.active.popleft()
            pair = (source, destination)
            state = self.pairs[pair]
            state["times"].popleft()
            state["users"][user] -= 1
            if state["users"][user] <= 0:
                del state["users"][user]
            if result == "Success":
                state["success"] -= 1
            elif result == "Fail":
                state["fail"] -= 1
            self.out_count[source] -= 1
            self.in_count[destination] -= 1
            if not state["times"]:
                del self.pairs[pair]
                self.out_neighbors[source].discard(destination)
                self.in_neighbors[destination].discard(source)

    def add(self, timestamp, source, destination, user, result, token):
        pair = (source, destination)
        state = self.pairs.get(pair)
        if state is None:
            state = {"times": deque(), "users": Counter(), "success": 0, "fail": 0}
            self.pairs[pair] = state
            self.out_neighbors[source].add(destination)
            self.in_neighbors[destination].add(source)
        state["times"].append(timestamp)
        state["users"][user] += 1
        if result == "Success":
            state["success"] += 1
        elif result == "Fail":
            state["fail"] += 1
        self.out_count[source] += 1
        self.in_count[destination] += 1
        self.active.append((timestamp, source, destination, user, result))
        self.history[source].append((timestamp, token))

    @staticmethod
    def _pair_attr(state, timestamp):
        if state is None:
            return [0.0, 0.0, 0.0, 0.0]
        count = len(state["times"])
        failures = state["fail"]
        return [
            math.log1p(count),
            math.log1p(len(state["users"])),
            failures / count if count else 0.0,
            max(0.0, timestamp - state["times"][-1]) / WINDOW_SECONDS,
        ]

    def _ranked_neighbors(self, host, incoming, timestamp):
        neighbors = self.in_neighbors[host] if incoming else self.out_neighbors[host]
        result = []
        for neighbor in neighbors:
            key = (neighbor, host) if incoming else (host, neighbor)
            state = self.pairs[key]
            result.append((len(state["times"]), state["times"][-1], neighbor))
        result.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return [host_id for _, _, host_id in result[: self.max_neighbors]]

    def snapshot(self, timestamp, source, destination, token, sample_position):
        hosts = {source, destination}
        for endpoint in (source, destination):
            hosts.update(self._ranked_neighbors(endpoint, False, timestamp))
            hosts.update(self._ranked_neighbors(endpoint, True, timestamp))
        hosts = sorted(hosts)
        host_id = {host: index for index, host in enumerate(hosts)}
        sequence = torch.zeros((len(hosts), self.max_length), dtype=torch.long)
        lengths = torch.zeros(len(hosts), dtype=torch.long)
        features = torch.zeros((len(hosts), 4), dtype=torch.float32)
        for host, index in host_id.items():
            events = self.history[host]
            while events and timestamp - events[0][0] > WINDOW_SECONDS:
                events.popleft()
            tokens = [event_token for _, event_token in events]
            if tokens:
                sequence[index, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
                lengths[index] = len(tokens)
            features[index] = torch.tensor(
                [
                    math.log1p(self.out_count[host]),
                    math.log1p(self.in_count[host]),
                    math.log1p(len(self.out_neighbors[host])),
                    math.log1p(len(self.in_neighbors[host])),
                ],
                dtype=torch.float32,
            )

        edges = []
        for left in hosts:
            for right in hosts:
                state = self.pairs.get((left, right))
                if state:
                    edges.append(
                        (
                            len(state["times"]),
                            left,
                            right,
                            self._pair_attr(state, timestamp),
                        )
                    )
        edges.sort(key=lambda edge: (-edge[0], edge[1], edge[2]))
        edges = edges[: self.max_edges]
        edge_index = (
            torch.tensor(
                [[host_id[s], host_id[d]] for _, s, d, _ in edges], dtype=torch.long
            )
            .t()
            .contiguous()
            if edges
            else torch.empty((2, 0), dtype=torch.long)
        )
        edge_attr = torch.tensor(
            [attrs for _, _, _, attrs in edges], dtype=torch.float32
        ).reshape(-1, 4)
        source_index, destination_index = host_id[source], host_id[destination]
        return Data(
            num_nodes=len(hosts),
            sequence=sequence,
            lengths=lengths,
            x=features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            edge_weight=torch.tensor(
                [count for count, *_ in edges], dtype=torch.float32
            ),
            target_index=torch.tensor(
                [[source_index], [destination_index]], dtype=torch.long
            ),
            target_attr=torch.tensor(
                [self._pair_attr(self.pairs.get((source, destination)), timestamp)],
                dtype=torch.float32,
            ),
            y=torch.tensor([token], dtype=torch.long),
            sample_position=torch.tensor([sample_position], dtype=torch.long),
        )
