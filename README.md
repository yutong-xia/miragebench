# MirageBench: When Does Lagged Causal Discovery Survive Latent Confounding?

<p align="center">
  <img src="img/framework.png" width="100%">
</p>

MirageBench is a benchmark of causal discovery under latent confounding in multivariate time series. It provides the controllable generator, supported method adapters, POLE evaluation, and configurations used in the paper. POLE evaluates pair ranking, operating-point selection, lag localization, and empirical error control according to each method's native output. 

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

Requires Python 3.9 or newer (tested on 3.11); NumPy, SciPy, scikit-learn and PyYAML install with
the package. Each baseline needing more installs its own extra, named beside it in
[Methods](#methods):

- `pip install -e ".[var]"` — VAR, MVGC, PWGC (statsmodels)
- `pip install -e ".[pcmci]"` — PCMCI, and the Tigramite CI backend (Tigramite)
- `pip install -e ".[neural]"` — the Neural Granger members and the neural worker methods (PyTorch)
- `pip install lingam` — VARLiNGAM, best given its own environment
- `pip install knockpy` — the model-X knockoff sampler, read only when a condition sets
  `use_knockpy`; the shipped Gaussian construction is used otherwise

Methods that need an external checkout, R, or a JVM run through a multi-environment worker; see
[Running experiments](#running-experiments).

## Quickstart

```bash
python examples/pole_quickstart.py
```

This generates one synthetic instance, runs SIS, and evaluates the supported POLE layers.

```bash
python scripts/run_csweep.py --config configs/csweep_validation.yaml
```

runs the same evaluation over a confounding grid for six selectors, writing one self-describing
run directory per cell under `experiments/`. 

## Data Generator

Every instance is generated in process.
`generate_st_scm` takes these core experimental knobs, with the paper's symbol where it has one:

| Argument                 | Meaning                | Symbol  |
| ------------------------ | ---------------------- | ------- |
| `n_nodes`              | observed variables     | `N`   |
| `n_timesteps`          | record length          | `T`   |
| `n_latent`             | latent drivers         | `H`   |
| `confounding_strength` | confounding strength   | `c`   |
| `group_size`           | latent loading breadth | `G_h` |
| `max_lag`              | maximum candidate lag  | `L`   |
| `seed`                 | random seed            |         |

## Supported Methods

Supported methods and variants are listed below. 

| Method                             | Output                         | POLE    | Setup / source                                                                                                                                  |
| ---------------------------------- | ------------------------------ | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| SIS                                | lagged set + scores            | P O L E | core, ours                                                                                                                                      |
| Knockoffs                          | lagged set + W scores          | P O L E | core (`knockpy` optional), amspector100/knockpy                                                                                               |
| CPSS                               | lagged set + selection freq.   | P O L E | core, ours                                                                                                                                      |
| Spectral deconfounder              | lagged set + scores            | P O L E | core, ours                                                                                                                                      |
| ParCorr–BH comparator             | lagged set + p-values          | P O L E | core, or`[pcmci]` for the Tigramite test                                                                                                      |
| PCMCI                              | lagged set + p-values          | P O L E | `[pcmci]`, jakobrunge/tigramite                                                                                                               |
| MVGC                               | lagged set + p-values          | P O L E | `[var]`, statsmodels                                                                                                                          |
| PWGC                               | lagged set + p-values          | P O L E | `[var]`, statsmodels                                                                                                                          |
| VAR                                | lagged coefficient scores      | P O L   | `[var]`, statsmodels                                                                                                                          |
| VARLiNGAM                          | lagged coefficient scores      | P O L   | `pip install lingam`, cdt15/lingam                                                                                                            |
| Neural Granger (cMLP)              | lagged scores                  | P O L   | `[neural]`, [iancovert/Neural-GC@c3263d4](https://github.com/iancovert/Neural-GC/tree/c3263d40433aaf3acc94c27a0c1abf9b8e9fcedf)                |
| Neural Granger (cMLP, CV-selected) | lagged scores                  | P O L   | `[neural]`, [iancovert/Neural-GC@c3263d4](https://github.com/iancovert/Neural-GC/tree/c3263d40433aaf3acc94c27a0c1abf9b8e9fcedf)                |
| Neural Granger (cLSTM)             | pair scores                    | P O     | `[neural]`, [iancovert/Neural-GC@c3263d4](https://github.com/iancovert/Neural-GC/tree/c3263d40433aaf3acc94c27a0c1abf9b8e9fcedf)                |
| CUTS+                              | pair score matrix              | P O     | its own environment,[jarrycyx/UNN@f865146](https://github.com/jarrycyx/UNN/tree/f865146dd07d724a85c227dac2851463d76cd732), needs `tensorboard` |
| CUTS                               | lagged score matrix            | P O L   | worker, jarrycyx/UNN, needs`tensorboard`                                                                                                      |
| DYNOTEARS                          | lagged adjacency weights       | P O L   | worker,`pip install causalnex`                                                                                                                |
| GVAR                               | lagged scores                  | P O L   | worker,`[neural]`, i6092467/GVAR, no license published                                                                                        |
| NTS-NOTEARS                        | lagged adjacency weights       | P O L   | worker,`[neural]`, xiangyu-sun-789/NTS-NOTEARS                                                                                                |
| TCDF                               | pair existence + one delay     | P O L   | worker,`[neural]`, M-Nauta/TCDF                                                                                                               |
| JRNGC                              | lagged scores                  | P O L   | worker,`[neural]`, ElleZWQ/JRNGC                                                                                                              |
| TSCI                               | pair score                     | P O     | worker,`[neural]`, KurtButler/tangentspaces                                                                                                   |
| oCSE                               | lagged set + causation entropy | P O L   | worker,`pip install causationentropy`                                                                                                         |
| TiMINo                             | lagged set, or a refusal       | O       | worker, R, Peters et al.'s unmodified release                                                                                                   |
| F-PCMCI                            | lagged set + p-values          | P O L   | worker,`fpcmci`, IDTxl, JPype and a JVM                                                                                                       |

Neural-GC and CUTS+ are vendored at the pinned commits linked above, each trimmed to the subset
their adapters need. SIS, CPSS,
spectral deconfounding, and the ParCorr–BH comparator are implemented locally from their published
descriptions.

## Running experiments

```bash
python scripts/run_csweep.py --config configs/csweep_validation.yaml --c 2.0 --seeds 0
```

runs one condition over a confounding grid; `--help` lists every override. A second
configuration, `configs/csweep_boundary.yaml`, runs the three FDR-controlled selectors across a
wider `--n-nodes`/`--n-latent` grid.

Methods that need an external checkout, R, or a JVM run through a multi-environment worker that
reads a shared, hashed record set, so every interpreter scores the same instance:

```bash
python scripts/make_canonical_records.py
python scripts/worker/worker.py --help
python scripts/score_worker_pairs.py --help
```

External checkouts resolve from `vendor/`, or from the directory named by
`MIRAGEBENCH_VENDOR_DIR`. `scripts/run_canonical_pairs.py --method <name>` scores a method that
runs directly in the main environment (the core selectors, VAR, VARLiNGAM, or Neural Granger) over
the same canonical record set the worker path reads, so its rows sit beside the worker methods' on
one shared instance.

## Evaluation

`evaluate_pole` evaluates each method on the POLE layers supported by its native output:

- **P** — pair ranking
- **O** — operating-point performance
- **L** — lag localization
- **E** — empirical error control

The evaluator does not infer an unsupported layer from another; for example, it never thresholds a
score-only method into a selected set. 

For a complete replicated FDP grid, run `miragebench-classify --help` to see the formal
recovery-classification CLI.

```python
from miragebench import BenchmarkInstance, build_candidate_edges, evaluate_pole, generate_st_scm
from miragebench.adapters import run_sis

scm = generate_st_scm(n_nodes=6, max_lag=2, n_timesteps=300, confounding_strength=1.0,
                      n_latent=1, group_size=6, seed=7)
candidates = build_candidate_edges(6, 2)
instance = BenchmarkInstance(scm.data, 6, 2, candidates, {"distances": scm.distances})
output = run_sis(instance, top_n=6, seed=7)
metrics = evaluate_pole(output, true_edges=scm.true_edges, n_nodes=6,
                        candidate_edges=candidates, shared_budget=6)
```

## Citation

If you use MirageBench in your research, please cite:

```bibtex
@inproceedings{xia2027miragebench,
  title={MirageBench: When Does Lagged Causal Discovery Survive Latent Confounding?},
  author={Xia, Yutong and Ng, See-Kiong and Zimmermann, Roger},
  booktitle={The Fifteenth International Conference on Learning Representations},
  year={2027}
}
```

## License

MirageBench is released under the [MIT License](LICENSE). Code under `third_party/` keeps its own license.
