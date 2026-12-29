"""Fast checks for the paper evaluation, without rerunning ORCA or the spectra."""
import math
import pickle
import unittest

import networkx as nx
import numpy as np
import pandas as pd

from LLMGraph.baselines.analysis.mmd import valid_fraction
from LLMGraph.baselines.eval_pred_graphs import CHECKPOINTS, MMD, TABLES, add_gem_col
from LLMGraph.baselines.get_expansion_dataset import rebuild
from LLMGraph.baselines.get_gag_graphs import load_predictions, validate


class TestExpansion(unittest.TestCase):
    def test_strict_cutoff(self):
        self.assertEqual(valid_fraction([0.099, 0.1, 0.101, 0.01, np.nan, 0.02],
                                        [2, 2.5, 2.5, 3, 2.5, 3.01]), 2 / 6)

    def test_round_before_scoring(self):
        df = pd.DataFrame([[0, 0, 0, 0, 1], [0.154, 0.498, 0.548, 0.278, 0.35]],
                          columns=MMD + ["valid"], index=["GT", "model"])
        scores = add_gem_col(df)
        expected = (0.35 + sum(1 / (1 + math.exp(m)) for m in (0.15, 0.50, 0.55, 0.28))) / 5
        self.assertAlmostEqual(scores.loc["model", "gem"], expected)
        self.assertTrue(np.isnan(scores.loc["GT", "gem"]))
        df.loc["model", "orbit_mmd"] = np.nan
        with self.assertRaises(ValueError):
            add_gem_col(df)

    def test_saved_predictions(self):
        self.assertEqual(set(load_predictions()), {"llmcitation" + ds for ds in TABLES})
        with self.assertRaises(ValueError):
            validate("empty", [nx.Graph() for _ in range(20)])

    def test_saved_splits(self):
        for name in TABLES:
            with (CHECKPOINTS / f"llmcitation{name}.pkl").open("rb") as f:
                saved = pickle.load(f)
            for split, graphs in rebuild(name).items():
                self.assertEqual(len(graphs), len(saved[split]))
                for g, h in zip(graphs, saved[split]):
                    self.assertEqual(list(g.nodes(data=True)), list(h.nodes(data=True)))
                    self.assertEqual(list(g.edges(data=True)), list(h.edges(data=True)))
                    self.assertTrue(all(list(g[n]) == list(h[n]) for n in g))


if __name__ == "__main__":
    unittest.main()
