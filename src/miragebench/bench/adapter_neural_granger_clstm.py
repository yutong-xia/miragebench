"""Neural Granger, the cLSTM variant of Tank et al. (2022): a pair summary, and no lag index."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

from .registry import Registration, register
from .schema import BenchmarkInstance, PairSummaryOutput

# Required Neural-GC source files are vendored locally under this pinned, minimal subtree.
THIRD_PARTY = Path(__file__).resolve().parents[3] / "third_party" / "neural_gc"
UPSTREAM_COMMIT = "c3263d40433aaf3acc94c27a0c1abf9b8e9fcedf"

# Fixed settings, and where each was read. hidden 100, lam_grid, lam_ridge 0.01, lr 1e-3, max_iter
# 2000 and train_frac 0.8 are the cMLP adapter's, held fixed across the two members; the cLSTM
# demo's own lam 10.0 and max_iter 20000 are not used. context 10 is the truncated-backpropagation
# sequence length from upstream's `clstm_lorenz_demo.ipynb` at the pinned commit, not a lag order.
FROZEN = {
    "hidden": 100,
    "context": 10,
    "lam_grid": (0.01, 0.02, 0.05, 0.1, 0.2, 0.5),
    "lam_ridge": 0.01,
    "lr": 1e-3,
    "max_iter": 2000,
    "train_frac": 0.8,
}


def _fit(cLSTM, train_model_ista, torch, X, n_nodes, lam, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = cLSTM(n_nodes, hidden=FROZEN["hidden"]).to(device)
    hist = train_model_ista(model, X, context=FROZEN["context"], lr=FROZEN["lr"],
                            max_iter=FROZEN["max_iter"], lam=lam,
                            lam_ridge=FROZEN["lam_ridge"], verbose=0)
    return model, hist


def _validation_mse(model, torch, arrange_input, Zva, context) -> float:
    """One-step squared error on the held-out tail: only the last position of each window scores."""
    with torch.no_grad():
        Xin, Y = arrange_input(Zva, context)             # (n_seq, context, p) each
        pred, _ = model(Xin)                             # (n_seq, context, p)
        err = (pred[:, -1, :] - Y[:, -1, :]) ** 2        # (n_seq, p), the tail, each point once
        per_target = err.mean(dim=0)                     # mean over time, per target
    return float(per_target.mean().item())               # then over targets


def run_neural_granger_clstm(instance: BenchmarkInstance, config: Dict) -> PairSummaryOutput:
    if not (THIRD_PARTY / "models" / "clstm.py").is_file():
        raise RuntimeError(f"required local Neural-GC source is missing at {THIRD_PARTY}")
    sys.path.insert(0, str(THIRD_PARTY))
    import torch
    from models.clstm import cLSTM, arrange_input, train_model_ista    # vendored, unmodified

    seed = int(config["seed"])
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    n = int(instance.n_nodes)
    context = int(FROZEN["context"])
    raw = np.asarray(instance.record, dtype=np.float32)
    if raw.shape[0] <= 2 * context:
        raise RuntimeError(f"record of length {raw.shape[0]} is too short for context {context}")
    n_train = int(round(FROZEN["train_frac"] * raw.shape[0]))
    # Fitted on the training segment only, then applied unchanged to the tail.
    mu = raw[:n_train].mean(axis=0)
    sd = raw[:n_train].std(axis=0)
    sd[sd == 0] = 1.0
    Z = (raw - mu) / sd
    Xtr = torch.tensor(Z[:n_train][None], device=device)
    Zva = torch.tensor(Z[n_train - context:], device=device)   # carry context into the tail

    t0 = time.time()
    scored = []
    for lam in FROZEN["lam_grid"]:
        model, _ = _fit(cLSTM, train_model_ista, torch, Xtr, n, lam, seed, device)
        v = _validation_mse(model, torch, arrange_input, Zva, context)
        if not np.isfinite(v):
            raise RuntimeError(f"validation error is {v} at lam={lam}; refusing to select on it")
        scored.append((v, lam))
    best = min(v for v, _ in scored)
    # Tie-break towards the sparser model.
    lam_star = max(lam for v, lam in scored if v == best)

    Zfull = (raw - raw.mean(axis=0)) / np.where(raw.std(axis=0) == 0, 1.0, raw.std(axis=0))
    Xfull = torch.tensor(Zfull[None], device=device)
    model, hist = _fit(cLSTM, train_model_ista, torch, Xfull, n, lam_star, seed, device)
    elapsed = time.time() - t0

    # `threshold=False` only: no selected set is manufactured from a zero test on shrunk weights.
    gc = model.GC(threshold=False).detach().cpu().numpy()
    if gc.shape != (n, n):
        raise RuntimeError(f"unexpected GC shape {gc.shape}; expected ({n}, {n}) with no lag axis")
    if not np.isfinite(gc).all():
        raise RuntimeError("the selected model produced a non-finite score")

    # --- readout. Upstream is [effect, cause]; transposed here to [cause, effect]. clstm.py, the
    # `loss_fn(pred[i][:, :, 0], Y[:, :, i])` line.
    score = np.asarray(gc, dtype=float).T
    idx = np.arange(n)
    score[idx, idx] = 0.0
    # --- end readout.

    off = ~np.eye(n, dtype=bool)
    peak = (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None
    return PairSummaryOutput(
        method="neural_granger_clstm", track="pair-summary", scores=score,
        meta={"upstream_commit": UPSTREAM_COMMIT, "frozen": dict(FROZEN),
              "lam_star": lam_star, "lam_path": [(l, v) for v, l in scored],
              "context": context, "context_is_not_a_lag": True,
              "emits_lag": False, "lag_index": "none; the weight matrix carries no lag axis",
              "n_exact_zero_offdiag": int((score[off] == 0.0).sum()), "n_offdiag": int(off.sum()),
              "selection": "none native; threshold=True refused, benchmark common budget applies",
              "early_stopped": bool(len(hist) < FROZEN["max_iter"] // 50),
              "elapsed_s": round(elapsed, 2), "device": str(device),
              "peak_gpu_mib": None if peak is None else round(peak, 1), "truth_seen": False},
    )


def register_neural_granger_clstm() -> None:
    register(Registration(
        name="neural_granger_clstm", track="pair-summary", family="dl",
        adapter=run_neural_granger_clstm,
        returned_object="weight-norm score per (source, target) pair with no lag index, at the "
                        "sparsity level selected by held-out one-step prediction error",
        native_target=None,
        upstream=f"iancovert/Neural-GC@{UPSTREAM_COMMIT[:10]}",
    ))
