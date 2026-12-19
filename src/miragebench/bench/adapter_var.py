"""Adapter: plain VAR -> LaggedScoreOutput. Ours; the fit comes from statsmodels.

statsmodels indexes `coefs[lag-1][i, j]` as the effect of `x_j(t-lag)` on `x_i(t)`, so candidate
`(j, i, lag)` reads `coefs[lag-1][i, j]`. That is the transpose of tigramite's convention. Sign is
discarded, because the truth is a set of unsigned direct lagged edges.
"""

# The fit is the released `statsmodels` package (BSD-3-Clause,
# https://github.com/statsmodels/statsmodels), reused as a baseline engine and not our
# contribution. Only the conversion below is ours.

from __future__ import annotations

import time
from typing import Dict

import numpy as np

from .registry import Registration, register
from .schema import BenchmarkInstance, LaggedScoreOutput

FROZEN = {"trend": "n"}     # zero-mean, trendless generator; fitting one adds a nuisance parameter


def run_var(instance: BenchmarkInstance, config: Dict) -> LaggedScoreOutput:
    from statsmodels.tsa.api import VAR

    seed = int(config["seed"])
    np.random.seed(seed)
    lag = int(instance.max_lag)
    X = np.asarray(instance.record, dtype=float)
    if X.ndim != 2 or X.shape[1] != instance.n_nodes:
        raise RuntimeError(f"unexpected record shape {X.shape} for N={instance.n_nodes}")

    t0 = time.time()
    fit = VAR(X).fit(lag, trend=FROZEN["trend"])
    elapsed = time.time() - t0

    coefs = np.asarray(fit.coefs)
    if coefs.shape != (lag, instance.n_nodes, instance.n_nodes):
        raise RuntimeError(f"unexpected coefs shape {coefs.shape}; the lag mapping would be wrong")

    scores = {}
    for (j, i, tau) in instance.candidate_edges:
        if not (1 <= tau <= lag):
            raise RuntimeError(f"candidate lag {tau} outside 1..{lag}")
        scores[(j, i, tau)] = float(abs(coefs[tau - 1][i, j]))
    if len(scores) != len(instance.candidate_edges):
        raise RuntimeError("the candidate universe was not covered exactly once")
    if not all(np.isfinite(v) for v in scores.values()):
        raise RuntimeError("VAR produced a non-finite score")

    return LaggedScoreOutput(
        method="var", track="lagged-score", scores=scores,
        meta={"upstream": "statsmodels", "frozen": dict(FROZEN), "lag": lag,
              "elapsed_s": round(elapsed, 2), "device": "cpu", "peak_gpu_mib": None,
              "sign_discarded": True, "truth_seen": False},
    )


def register_var() -> None:
    register(Registration(
        name="var", track="lagged-score", family="statistical",
        adapter=run_var,
        returned_object="absolute lagged VAR coefficient per (source, target, lag)",
        native_target=None,
        upstream="statsmodels (released package)",
    ))
