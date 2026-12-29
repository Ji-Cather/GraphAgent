"""Validate the saved citation predictions or extract windows from a new simulation."""
import argparse
from pathlib import Path

import networkx as nx
import torch

if __package__:
    from .citation_llm_graphs import build_citation_graph
else:
    from citation_llm_graphs import build_citation_graph


CHECKPOINT = Path(__file__).resolve().parent / "baseline_checkpoints" / "gag_generated.pt"
DATASETS = ("llmcitationciteseer", "llmcitationcora")
COUNT, SIZE, PREFIX = 20, 1000, 445


def validate(name, graphs):
    if not isinstance(graphs, (list, tuple)) or len(graphs) != COUNT:
        raise ValueError(f"{name}: expected {COUNT} saved graphs")
    for i, graph in enumerate(graphs, 1):
        if not isinstance(graph, nx.Graph) or len(graph) != SIZE or not graph.number_of_edges():
            raise ValueError(f"{name} graph {i}: expected {SIZE} nodes and at least one edge")


def load_predictions(path=CHECKPOINT):
    """Load only the two paper datasets from a trusted NetworkX checkpoint."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    for name in DATASETS:
        validate(name, saved.get(name))
    return {name: saved[name] for name in DATASETS}


def extract(path, name):
    records = torch.load(path, map_location="cpu", weights_only=True)
    required = PREFIX + COUNT + SIZE
    if len(records) < required:
        raise ValueError(f"{name}: got {len(records)} records, need at least {required} "
                         "including the generated papers")
    graph = build_citation_graph(records)
    nodes = list(graph)
    graphs = [nx.Graph(graph.subgraph(nodes[start:start + SIZE]))
              for start in range(PREFIX + 1, PREFIX + COUNT + 1)]
    validate(name, graphs)
    return graphs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--citeseer", type=Path, help="Simulated CiteSeer article_meta_info.pt")
    parser.add_argument("--cora", type=Path, help="Simulated Cora article_meta_info.pt")
    parser.add_argument("--out", type=Path, help="New checkpoint path for extracted graphs")
    args = parser.parse_args()
    sources = dict(zip(DATASETS, (args.citeseer, args.cora)))
    if any(sources.values()):
        if not args.out or args.out.exists() or args.out.resolve() == CHECKPOINT.resolve():
            parser.error("Supply a new --out path. Existing checkpoints are preserved.")
        predictions = {name: extract(path, name) for name, path in sources.items() if path}
        with args.out.open("xb") as f:
            torch.save(predictions, f)
        print(f"Saved extracted predictions to {args.out}")
    else:
        if args.out:
            parser.error("--out requires --citeseer or --cora")
        predictions = load_predictions()
        print(f"Validated saved predictions from {CHECKPOINT}")
    for name, graphs in predictions.items():
        print(f"{name}: {len(graphs)} graphs, {SIZE} nodes per graph, "
              f"at least {min(g.number_of_edges() for g in graphs)} edges per graph")


if __name__ == "__main__":
    main()
