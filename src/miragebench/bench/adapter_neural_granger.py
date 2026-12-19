"""Adapter: Neural Granger (cMLP) -> LaggedScoreOutput.

`GC(threshold=False, ignore_lag=False)` is `(i, j, k)`, the first-layer weight norm from series j at
kernel index k into the network predicting i; `threshold=True` is never called.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

from .registry import Registration, register
from .schema import BenchmarkInstance, LaggedScoreOutput

# Required Neural-GC source files are vendored locally under this pinned, minimal subtree.
THIRD_PARTY = Path(__file__).resolve().parents[3] / "third_party" / "neural_gc"
UPSTREAM_COMMIT = "c3263d40433aaf3acc94c27a0c1abf9b8e9fcedf"

# Fixed settings. The adapter never tunes them.
FROZEN = {
    "hidden": [100],
    "lam": 0.05,
    "lam_ridge": 0.01,
    "penalty": "H",
    "lr": 1e-3,
    "max_iter": 2000,
}


def run_neural_granger(instance: BenchmarkInstance, config: Dict) -> LaggedScoreOutput:
    if not (THIRD_PARTY / "models" / "cmlp.py").is_file():
        raise RuntimeError(f"required local Neural-GC source is missing at {THIRD_PARTY}")
    sys.path.insert(0, str(THIRD_PARTY))
    import torch
    from models.cmlp import cMLP, train_model_ista           # vendored, unmodified

    seed = int(config["seed"])
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    lag = int(instance.max_lag)                # the benchmark's L, not an upstream default
    X = torch.tensor(np.asarray(instance.record, dtype=np.float32)[None], device=device)

    t0 = time.time()
    model = cMLP(instance.n_nodes, lag=lag, hidden=FROZEN["hidden"]).to(device)
    train_model_ista(model, X, lam=FROZEN["lam"], lam_ridge=FROZEN["lam_ridge"],
                     lr=FROZEN["lr"], penalty=FROZEN["penalty"], max_iter=FROZEN["max_iter"],
                     verbose=0)
    elapsed = time.time() - t0

    gc = model.GC(threshold=False, ignore_lag=False).detach().cpu().numpy()   # (p, p, lag)
    if gc.shape != (instance.n_nodes, instance.n_nodes, lag):
        raise RuntimeError(f"unexpected GC shape {gc.shape}; the lag mapping would be wrong")

    # Kernel index is oldest-first: (i, j, k) -> candidate (j, i, lag - k). Upstream
    # Upstream models/cmlp.py: the `nn.Conv1d(num_series, hidden, lag)` first layer.
    scores = {}
    for (j, i, tau) in instance.candidate_edges:
        scores[(j, i, tau)] = float(gc[i, j, lag - tau])
    if len(scores) != len(instance.candidate_edges):
        raise RuntimeError("the candidate universe was not covered exactly once")

    peak = (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None
    return LaggedScoreOutput(
        method="neural_granger_cmlp", track="lagged-score", scores=scores,
        meta={"upstream_commit": UPSTREAM_COMMIT, "frozen": dict(FROZEN), "lag": lag,
              "elapsed_s": round(elapsed, 2), "device": str(device),
              "peak_gpu_mib": None if peak is None else round(peak, 1),
              "threshold_path_used": False, "truth_seen": False},
    )


def register_neural_granger() -> None:
    register(Registration(
        name="neural_granger_cmlp", track="lagged-score", family="dl",
        adapter=run_neural_granger,
        returned_object="continuous weight-norm score per (source, target, lag)",
        native_target=None,                    # the method declares no nominal error level
        upstream=f"iancovert/Neural-GC@{UPSTREAM_COMMIT[:10]}",
    ))
