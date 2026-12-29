"""Recompute the CiteSeer and Cora graph expansion tables from saved predictions."""
import argparse
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import tempfile

if __name__ == "__main__":
    # Make the documented file invocation independent of PYTHONPATH and the cwd.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS"):
        os.environ[env] = "1"

import networkx as nx
import numpy as np
import pandas as pd
import torch

from LLMGraph.baselines.analysis import graph_metrics, mmd
from LLMGraph.baselines.get_expansion_dataset import citation_graph, source_rows
from LLMGraph.baselines.get_gag_graphs import COUNT, SIZE, load_predictions, validate


HERE = Path(__file__).resolve().parent
CHECKPOINTS = HERE / "baseline_checkpoints"
TABLES = {"citeseer": "Table2-CiteSeer", "cora": "Table11-Cora"}
LEARNED = {"bigg": "bigg_gen", "gran": "gran_gen", "bwr_graphrnn": "bwr_graphrnn",
           "graphmaker_sync": "graphmaker_sync", "ppgn": "l_ppgn"}
MMD = ["degree_mmd", "cluster_mmd", "spectra_mmd", "orbit_mmd"]


def generated_random_graphs(dataset, seed):
    # All five generators share one stream, reset independently for each dataset.
    rng = random.Random(seed)
    source = citation_graph(source_rows(dataset, None))
    degree = source.number_of_edges() / len(source)
    p = degree / (len(source) - 1)
    m = max(1, int(degree // 2))
    k = max(2, int(degree * 2))
    graphs = {name: [] for name in ("er", "ba", "small_world_graph", "sbm_graph", "gn_graph")}
    for _ in range(COUNT):
        graphs["er"].append(nx.erdos_renyi_graph(SIZE, p, seed=rng))
        graphs["ba"].append(nx.barabasi_albert_graph(SIZE, m, seed=rng))
        graphs["small_world_graph"].append(nx.connected_watts_strogatz_graph(SIZE, k, 0.1, seed=rng))
        graphs["sbm_graph"].append(nx.stochastic_block_model([SIZE // 6] * 6, [[0.1] * 6] * 6, seed=rng))
        graphs["gn_graph"].append(nx.Graph(nx.gn_graph(SIZE, seed=rng)))
    return graphs


def learned_graphs(folder, key):
    path = CHECKPOINTS / folder / key / "pred_graphs.pt"
    # These trusted checkpoints contain NetworkX objects, not just tensor weights.
    saved = torch.load(path, map_location="cpu", weights_only=False)
    selected = [g for g in saved["pred_graphs"] if len(g) > 950][:COUNT]
    if len(selected) != COUNT:
        raise ValueError(f"{path} has only {len(selected)} eligible predictions")
    return [nx.Graph(g.subgraph(list(g)[:SIZE])) for g in selected]


def add_gem_col(df):
    """Round the inputs once, then retain full GEM precision for ranking."""
    scores = df.astype(float).round(2)
    if not np.isfinite(scores[MMD + ["valid"]].to_numpy()).all():
        raise ValueError("An MMD or Valid score is missing or non-finite")
    scores["gem"] = ((1 / (1 + np.exp(scores[MMD]))).sum(axis=1) + scores.valid) / 5
    scores.loc["GT", "gem"] = np.nan
    return scores


def eval_citation_graphs(dataset, gag, test_dir, seed):
    key = "llmcitation" + dataset
    with (test_dir / (key + ".pkl")).open("rb") as f:
        gt = pickle.load(f)["test"]
    validate(key, gt)
    print(f"{dataset}: evaluating {COUNT} graphs per method", flush=True)
    reference = mmd.get_graph_statistics(gt)
    rows = {"GT": mmd.compare_graph_statistics(reference, reference)}
    graphs = generated_random_graphs(dataset, seed)
    for model, folder in LEARNED.items():
        graphs[model] = learned_graphs(folder, key)
    graphs["gag"] = gag[key]
    for model, samples in graphs.items():
        print(f"  {model}", flush=True)
        rows[model] = mmd.compare_graph_statistics(mmd.get_graph_statistics(samples), reference)
    raw = pd.DataFrame.from_dict(rows, orient="index")
    raw.index.name = "model"
    scores = add_gem_col(raw)
    scores["rank"] = scores.gem.rank(ascending=False, method="min").astype("Int64")
    raw["gem"] = scores.gem
    return raw, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*TABLES, "both"], default="both")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test-dir", type=Path, default=CHECKPOINTS,
                        help="Directory containing the two rebuilt .pkl files")
    parser.add_argument("--out", type=Path, default=Path("output/reproduction"))
    parser.add_argument("--orca", type=Path, help="Existing native ORCA executable")
    args = parser.parse_args()
    predictions = load_predictions()
    datasets = TABLES if args.dataset == "both" else [args.dataset]
    with tempfile.TemporaryDirectory() as tmp:
        orca = args.orca
        if orca is None:
            # The legacy orca.exe is Linux-only. Build the same source on the host.
            orca = Path(tmp) / "orca"
            compiler = [os.environ.get("CXX", "c++")]
            if sys.platform == "darwin" and "CXX" not in os.environ:
                # Use native developer tools even when Python runs under Rosetta.
                compiler = ["/usr/bin/arch", "-arm64", "-x86_64", "/usr/bin/c++"]
            subprocess.run([*compiler, "-O2", "-std=c++11",
                            str(HERE / "analysis/orca.cpp"), "-o", str(orca)], check=True)
        graph_metrics.ORCA_PATH = str(orca.resolve(strict=True))
        for dataset in datasets:
            raw, scores = eval_citation_graphs(dataset, predictions, args.test_dir, args.seed)
            args.out.mkdir(parents=True, exist_ok=True)
            name = TABLES[dataset]
            raw.to_csv(args.out / (name + "-raw.csv"))
            scores.to_csv(args.out / (name + ".csv"), float_format="%.2f")
            print(scores[MMD + ["D", "alpha", "valid", "gem", "rank"]].to_string())
            best = scores.gem.drop(["GT", "gag"]).idxmax()
            gap = scores.loc["gag", "gem"] / scores.loc[best, "gem"] - 1
            print(f"{dataset} (seed {args.seed}): GAG {scores.loc['gag', 'gem']:.8f}, "
                  f"best baseline {best} {scores.loc[best, 'gem']:.8f}, "
                  f"relative difference {gap:+.2%}", flush=True)


if __name__ == "__main__":
    main()
