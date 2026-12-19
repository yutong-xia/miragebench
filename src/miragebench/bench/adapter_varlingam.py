"""Adapter: VARLiNGAM -> LaggedScoreOutput. Ours; the method comes from the released `lingam`.

`adjacency_matrices_[k][i, j]` is the effect of series j at lag k on series i, so candidate
`(j, i, k)` reads it directly; index 0 is contemporaneous, sign is discarded, and `prune=False`.
"""

# The method is VARLiNGAM, run through the released `lingam` package (MIT,
# https://github.com/cdt15/lingam), reused as a baseline engine and not our contribution.
# Only the conversion below is ours.

from __future__ import annotations

import time
from typing import Dict

import numpy as np

from .registry import Registration, register
from .schema import BenchmarkInstance, LaggedScoreOutput

# Fixed settings. The adapter never tunes them.
FROZEN = {
    "prune": False,       # keep the ranking the track scores; pruning is not an error-rate rule
    "criterion": None,    # order selection off: lags is fixed at the generator's true L
}


def run_varlingam(instance: BenchmarkInstance, config: Dict) -> LaggedScoreOutput:
    import lingam                                            # released package, MIT

    seed = int(config["seed"])
    np.random.seed(seed)

    lag = int(instance.max_lag)               # the benchmark's L, the favourable choice
    X = np.asarray(instance.record, dtype=float)
    if X.ndim != 2 or X.shape[1] != instance.n_nodes:
        raise RuntimeError(f"unexpected record shape {X.shape} for N={instance.n_nodes}")

    t0 = time.time()
    model = lingam.VARLiNGAM(lags=lag, criterion=FROZEN["criterion"],
                             prune=FROZEN["prune"], random_state=seed)
    model.fit(X)
    elapsed = time.time() - t0

    A = np.asarray(model.adjacency_matrices_)                # (lag + 1, N, N)
    if A.shape != (lag + 1, instance.n_nodes, instance.n_nodes):
        raise RuntimeError(f"unexpected adjacency shape {A.shape}; the lag mapping would be wrong")

    # [k][i, j] -> candidate (j, i, k). k=0 is contemporaneous and is not in the universe.
    scores = {}
    for (j, i, tau) in instance.candidate_edges:
        if not (1 <= tau <= lag):
            raise RuntimeError(f"candidate lag {tau} outside 1..{lag}")
        scores[(j, i, tau)] = float(abs(A[tau][i, j]))
    if len(scores) != len(instance.candidate_edges):
        raise RuntimeError("the candidate universe was not covered exactly once")
    if not all(np.isfinite(v) for v in scores.values()):
        raise RuntimeError("VARLiNGAM produced a non-finite score")

    return LaggedScoreOutput(
        method="varlingam", track="lagged-score", scores=scores,
        meta={"upstream": "lingam==" + getattr(lingam, "__version__", "unknown"),
              "frozen": dict(FROZEN), "lag": lag, "elapsed_s": round(elapsed, 2),
              "device": "cpu", "peak_gpu_mib": None,
              "prune_path_used": False, "sign_discarded": True, "truth_seen": False},
    )


def register_varlingam() -> None:
    register(Registration(
        name="varlingam", track="lagged-score", family="statistical",
        adapter=run_varlingam,
        returned_object="absolute lagged VAR-LiNGAM coefficient per (source, target, lag)",
        native_target=None,                    # the method declares no nominal error level
        upstream="cdt15/lingam (PyPI release)",
    ))
