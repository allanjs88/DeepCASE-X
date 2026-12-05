"""Export exact model-input graphs to JSON for the lightweight API (no retraining)."""

import argparse
import csv
import json
from pathlib import Path

import torch

from ..preprocessing.dataset import GraphDataset

from ..paths import project_root

ROOT = project_root()


def graph_view(graph, record, context_length=10):
    source, destination = graph.target_index.reshape(-1).tolist()
    nodes = []
    for index in range(graph.num_nodes):
        role = (
            "source"
            if index == source
            else "destination"
            if index == destination
            else "neighbor"
        )
        label = (
            record["source_computer"]
            if role == "source"
            else record["destination_computer"]
            if role == "destination"
            else f"Host node {index}"
        )
        nodes.append(
            dict(
                id=index,
                label=label,
                role=role,
                host_name_known=role != "neighbor",
                tokens=graph.sequence[index].tolist(),
                length=int(graph.lengths[index]),
                features=graph.x[index].tolist(),
            )
        )
    edges = [
        dict(
            source=int(a),
            destination=int(b),
            count=int(graph.edge_weight[i]),
            features=graph.edge_attr[i].tolist(),
        )
        for i, (a, b) in enumerate(graph.edge_index.t().tolist())
    ]
    return dict(
        input_line=int(record["input_line"]),
        timestamp=int(record["timestamp"]),
        context_length=context_length,
        window_seconds=300,
        target=dict(
            source=source,
            destination=destination,
            category=int(graph.y.item()),
            features=graph.target_attr.reshape(-1).tolist(),
        ),
        nodes=nodes,
        edges=edges,
        note="Historical edges are directed and aggregate prior events. The dashed target is not added to history. Neighbor host names and individual history timestamps were not saved in this cache; anonymous node labels are local to this snapshot.",
    )


def export_graphs(run, cache_path=None):
    run = Path(run).resolve()
    metadata = json.loads((run / "clusters.json").read_text())
    cache_path = Path(cache_path or metadata["source_cache"])
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    checkpoint = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    if checkpoint["vocabulary"] != cache["vocabulary"]:
        raise ValueError("Model/cache vocabulary mismatch")
    context = checkpoint["config"]["context"]
    by_line = {int(r["input_line"]): i for i, r in enumerate(cache["records"])}
    dataset = GraphDataset(cache["test"], context)
    graphs = {}
    with (run / "clusters.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            line = int(record["input_line"])
            original = cache["records"][by_line[line]]
            for key in (
                "timestamp",
                "source_computer",
                "destination_computer",
                "event_category_id",
            ):
                if str(record[key]) != str(original[key]):
                    raise ValueError(f"Event metadata mismatch at row {line}: {key}")
            graph = dataset[by_line[line]]
            source = int(graph.target_index[0, 0])
            if graph.sequence[source].tolist() != json.loads(record["context_tokens"]):
                raise ValueError(
                    f"Context differs from clustered model input at row {line}"
                )
            if int(graph.y.item()) != int(record["event_category_id"]):
                raise ValueError(f"Target category mismatch at row {line}")
            graphs[str(line)] = graph_view(graph, record, context)
    result = dict(
        format_version=1,
        source_cache=str(cache_path.resolve()),
        vocabulary={str(v): k for k, v in cache["vocabulary"].items()},
        graphs=graphs,
    )
    temporary = run / "graph_views.json.tmp"
    temporary.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False))
    temporary.replace(run / "graph_views.json")
    print(
        f"Exported {len(graphs)} exact model-input graph views to {run / 'graph_views.json'}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--cache", type=Path, help="Override source cache path if it has moved"
    )
    args = parser.parse_args()
    export_graphs(args.run, args.cache)


if __name__ == "__main__":
    main()
