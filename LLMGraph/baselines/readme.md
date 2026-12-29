# Reproducing Tables 2 and 11

Run these commands in the repository root using Python 3.9 and a C++11 compiler.
The evaluator builds ORCA in a temporary directory from `analysis/orca.cpp`.
Use `--orca /path/to/orca` to supply an existing native executable.

```sh
python -m pip install -r LLMGraph/baselines/requirements-eval.txt
python LLMGraph/baselines/eval_pred_graphs.py
```

The default run evaluates CiteSeer and Cora. It writes `Table2-CiteSeer.csv`
and `Table11-Cora.csv` in `output/reproduction/`. Each `-raw.csv` retains
the MMDs before rounding, the fitted statistics and the full-precision GEM.
The [reference CSVs](reference/) are included for comparison. The evaluator
never reads them. The GT row is the reference set. A blank fit statistic indicates that at
least one of the 20 graphs has an undefined value for that statistic.

The release includes the two test splits, the GAG predictions and the
predictions of the five learned baselines. No LLM, API key or training run
is needed to evaluate them. Only load trusted checkpoint and pickle files.
To verify the saved predictions, rebuild both datasets in a new directory
and run the evaluation against those rebuilt test graphs, use

```sh
python LLMGraph/baselines/get_gag_graphs.py
python LLMGraph/baselines/get_expansion_dataset.py --out data
python LLMGraph/baselines/eval_pred_graphs.py --test-dir data --out output/rebuilt
python -m unittest LLMGraph.baselines.test_expansion
```

The four files in `expansion_inputs/` contain the source records and window
manifests. CiteSeer uses 158 training graphs, 32 validation graphs and 20
test graphs. Cora uses 160, 32 and 20. Each test window contains 1,000
papers and shifts by one paper. The dataset builder refuses to overwrite
existing data. The default evaluator reads `baseline_checkpoints/`.

Each dataset starts a fresh random stream with seed 0. The rule-based
generators run in the order ER, BA, Small-World, SBM and GN for each of
20 iterations. The original MMD bins are retained. Valid counts graphs
with unrounded D < 0.1 and 2 ≤ alpha ≤ 3. GEM averages Valid with the
four values 1 / (1 + exp(m)), where m is an MMD rounded to two decimal
places. Ranks and relative differences use GEM before display rounding.
The spectral histogram can vary at bin boundaries across numerical
libraries. The reference run used Python 3.9.23 on macOS (x86_64 Python,
OpenBLAS) and the versions in `requirements-eval.txt`.

## Extracting predictions from a new simulation

The bundled 445-paper seeds alone cannot generate prediction windows.
For new simulations, supply expanded article metadata and a fresh output path
to `get_gag_graphs.py --citeseer PATH --cora PATH --out NEW.pt`.
The saved predictions remain unchanged.

For simulation examples, see the [repository guide](../../README.md).
These configuration examples are independent of the evaluation of the saved
predictions. The reference results do not require a simulation endpoint.
