"""Rebuild the saved CiteSeer and Cora expansion graphs without reading any pickle.

Run from the repository root with python LLMGraph/baselines/get_expansion_dataset.py.
The bundled source records contain titles, times, topics and in-corpus citations.
The window manifests preserve the unseeded starts and iteration order recovered
from the saved graphs. The CiteSeer test windows use real papers in time order.
"""
import argparse
import gzip
import hashlib
import json
import pickle
from pathlib import Path

import networkx as nx
import numpy as np


INPUTS = Path(__file__).resolve().with_name("expansion_inputs")
SOURCES = {
    "citeseer": "GAG_data/data/citeseer/data/article_meta_info.pt",
    "cora": "cora/data/article_meta_info.pt",
}
SPLIT_COUNTS = {"citeseer": (158, 32, 20), "cora": (160, 32, 20)}
MAX_TRAIN_SIZE = 512
TEST_SIZE = 1000


def read_input(name, kind):
    with gzip.open(INPUTS / f"{name}_{kind}.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def source_rows(name, data_root):
    if data_root is None:
        return read_input(name, "source")

    import torch

    path = Path(data_root) / SOURCES[name]
    raw = torch.load(path, map_location="cpu", weights_only=True)
    return [
        [title, item["time"], item["topic"], [t for t in item["cited_articles"] if t in raw]]
        for title, item in raw.items()
    ]


def citation_graph(rows):
    # Stable sorting preserves file order for tied dates, including all of Cora.
    ordered = sorted(rows, key=lambda row: row[1])
    ids = {row[0]: str(i) for i, row in enumerate(ordered)}
    graph = nx.DiGraph()
    for title, time, topic, _ in ordered:
        graph.add_node(ids[title], title=title, time=time, topic=topic)
    for title, _, _, references in ordered:
        graph.add_edges_from((ids[cited], ids[title]) for cited in references)
    return graph


def induced_window(source, start, size, entry):
    # A subgraph view can iterate over a set. Restore the saved order explicitly.
    window = [str(i) for i in range(start, start + size)]
    nodes = [window[j] for j in entry["order"]] if "order" in entry else window
    scan = [window[j] for j in entry["scan"]] if "scan" in entry else nodes
    selected = set(window)
    if any(len(order) != size or set(order) != selected for order in (nodes, scan)):
        raise ValueError("Invalid window iteration order")
    graph = nx.Graph()
    graph.add_nodes_from((n, source.nodes[n]) for n in nodes)
    graph.add_edges_from((u, v) for u in scan for v in source[u] if v in selected)
    return graph


def rebuild(name, data_root=None):
    spec = read_input(name, "windows")
    rows = source_rows(name, data_root)
    if digest(rows) != spec["source_sha256"]:
        raise ValueError(f"{name} source records or their order differ from the archive")
    source = citation_graph(rows)
    result = {"train": [], "val": [], "test": []}
    for split, expected in zip(result, SPLIT_COUNTS[name]):
        entries = spec[split]
        if len(entries) != expected:
            raise ValueError(f"Expected {expected} saved windows for {name}/{split}")
        if split != "test":
            # NumPy seeded the sizes only. The original Python randint was unseeded.
            # Draw indices skip the two CiteSeer training graphs removed by filtering.
            seed, count = (0, 160) if split == "train" else (1, 32)
            sizes = np.random.default_rng(seed).integers(64, MAX_TRAIN_SIZE, count, endpoint=True)
        for i, entry in enumerate(entries, 1):
            if split == "test":
                # Original tail slice nodes[-1000-i:-i] for i = 1, ..., 20.
                start, size = len(source) - TEST_SIZE - i, TEST_SIZE
            else:
                start, size = entry["start"], int(sizes[entry["draw"]])
                if start < 0 or start + size > MAX_TRAIN_SIZE:
                    raise ValueError(f"Invalid {name}/{split} window {i}")
            graph = induced_window(source, start, size, entry)
            if split == "train" and max(map(len, nx.connected_components(graph))) <= 2:
                raise ValueError(f"Rejected training graph in {name} window {i}")
            fingerprint = digest([[n, graph.nodes[n], list(graph[n])] for n in graph])
            if fingerprint != entry["graph_sha256"]:
                raise ValueError(f"Graph mismatch in {name}/{split} window {i}")
            result[split].append(graph)

    prior = {n for split in ("train", "val") for g in result[split] for n in g}
    later = {n for g in result["test"] for n in g}
    if prior & later:
        raise ValueError(f"{name} test nodes overlap training or validation")
    if name == "citeseer":
        last_train = max(source.nodes[n]["time"] for n in prior)
        first_test = min(source.nodes[n]["time"] for n in later)
        if first_test <= last_train:
            raise ValueError("CiteSeer test must be strictly later than training and validation")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"),
                        help="Output directory (default ./data). Existing files are preserved.")
    parser.add_argument("--data-root", type=Path,
                        help="Read the two original .pt files under this LLM4Graph root.")
    args = parser.parse_args()
    paths = {name: args.out / f"llmcitation{name}.pkl" for name in SOURCES}
    for path in paths.values():
        if path.exists():
            parser.error(f"Refusing to overwrite {path}. Choose a different --out directory.")
    datasets = {name: rebuild(name, args.data_root) for name in paths}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, path in paths.items():
        with path.open("xb") as f:
            pickle.dump(datasets[name], f, protocol=4)
        print(path, {split: len(graphs) for split, graphs in datasets[name].items()})


if __name__ == "__main__":
    main()
