"""Neural Granger (cMLP) with its sparsity level selected by held-out one-step prediction error.

The split is contiguous and never shuffled and the normalization is fitted on the training segment
alone, so the validation tail does not leak into training. An empty support is a result rather than
a failure and is reported as one.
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

FROZEN = {
    "hidden": [100],
    "lam_grid": (0.01, 0.02, 0.05, 0.1, 0.2, 0.5),
    "lam_ridge": 0.01,
    "penalty": "H",
    "lr": 1e-3,
    "max_iter": 2000,
    "train_frac": 0.8,
}


def _fit(cMLP, train_model_ista, torch, X, n_nodes, lag, lam, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = cMLP(n_nodes, lag=lag, hidden=FROZEN["hidden"]).to(device)
    hist = train_model_ista(model, X, lam=lam, lam_ridge=FROZEN["lam_ridge"], lr=FROZEN["lr"],
                            penalty=FROZEN["penalty"], max_iter=FROZEN["max_iter"], verbose=0)
    return model, hist


def _validation_mse(model, torch, Xva, lag) -> float:
    """One-step squared error, averaged over held-out time points and then over targets."""
    with torch.no_grad():
        pred = model(Xva[:, :-1])                    # (1, T-lag, p)
    truth = Xva[:, lag:]
    per_target = ((pred - truth) ** 2).mean(dim=1).squeeze(0)     # mean over time, per target
    return float(per_target.mean().item())                        # then over targets


def run_neural_granger_cv(instance: BenchmarkInstance, config: Dict) -> LaggedScoreOutput:
    if not (THIRD_PARTY / "models" / "cmlp.py").is_file():
        raise RuntimeError(f"required local Neural-GC source is missing at {THIRD_PARTY}")
    sys.path.insert(0, str(THIRD_PARTY))
    import torch
    from models.cmlp import cMLP, train_model_ista           # vendored, unmodified

    seed = int(config["seed"])
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    lag = int(instance.max_lag)
    raw = np.asarray(instance.record, dtype=np.float32)
    n_train = int(round(FROZEN["train_frac"] * raw.shape[0]))
    # Fitted on the training segment only, then applied unchanged to the tail.
    mu = raw[:n_train].mean(axis=0)
    sd = raw[:n_train].std(axis=0)
    sd[sd == 0] = 1.0
    Z = (raw - mu) / sd
    Xtr = torch.tensor(Z[:n_train][None], device=device)
    Xva = torch.tensor(Z[n_train - lag:][None], device=device)   # carry lag context into the tail

    t0 = time.time()
    scored = []
    for lam in FROZEN["lam_grid"]:
        model, _ = _fit(cMLP, train_model_ista, torch, Xtr, instance.n_nodes, lag, lam, seed, device)
        v = _validation_mse(model, torch, Xva, lag)
        if not np.isfinite(v):
            raise RuntimeError(f"validation error is {v} at lam={lam}; refusing to select on it")
        scored.append((v, lam))
    best = min(v for v, _ in scored)
    # Tie-break towards the sparser model.
    lam_star = max(lam for v, lam in scored if v == best)

    # Retrain on the full record at the selected lambda: one model produces all three outputs.
    Zfull = (raw - raw.mean(axis=0)) / np.where(raw.std(axis=0) == 0, 1.0, raw.std(axis=0))
    Xfull = torch.tensor(Zfull[None], device=device)
    model, hist = _fit(cMLP, train_model_ista, torch, Xfull, instance.n_nodes, lag, lam_star,
                       seed, device)
    elapsed = time.time() - t0

    gc = model.GC(threshold=False, ignore_lag=False).detach().cpu().numpy()
    sup = model.GC(threshold=True, ignore_lag=False).detach().cpu().numpy().astype(bool)
    if gc.shape != (instance.n_nodes, instance.n_nodes, lag):
        raise RuntimeError(f"unexpected GC shape {gc.shape}; the lag mapping would be wrong")
    if not np.isfinite(gc).all():
        raise RuntimeError("the selected model produced a non-finite score")

    scores, selected = {}, []
    # Kernel index is oldest-first: (i, j, k) -> candidate (j, i, lag - k). Upstream
    # Upstream models/cmlp.py: the `nn.Conv1d(num_series, hidden, lag)` first layer.
    for (j, i, tau) in instance.candidate_edges:
        scores[(j, i, tau)] = float(gc[i, j, lag - tau])
        if sup[i, j, lag - tau]:
            selected.append((j, i, tau))

    peak = (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None
    return LaggedScoreOutput(
        method="neural_granger_cmlp_cv", track="lagged-score", scores=scores,
        meta={"upstream_commit": UPSTREAM_COMMIT, "frozen": dict(FROZEN), "lag": lag,
              "lam_star": lam_star, "lam_path": [(l, v) for v, l in scored],
              "n_selected": len(selected), "empty_support": len(selected) == 0,
              "selected": selected, "converged": bool(len(hist) < FROZEN["max_iter"]),
              "elapsed_s": round(elapsed, 2), "device": str(device),
              "peak_gpu_mib": None if peak is None else round(peak, 1), "truth_seen": False},
    )


def register_neural_granger_cv() -> None:
    register(Registration(
        name="neural_granger_cmlp_cv", track="lagged-score", family="dl",
        adapter=run_neural_granger_cv,
        returned_object="weight-norm score per (source, target, lag), plus the method's own "
                        "exact-zero support at the selected sparsity level",
        native_target=None,
        upstream=f"iancovert/Neural-GC@{UPSTREAM_COMMIT[:10]}",
    ))
