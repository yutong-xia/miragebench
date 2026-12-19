"""TSCI (Tangent Space Causal Inference, NeurIPS 2024), standardized to the worker adapter output.

Butler, Waxman and Djuric, github.com/KurtButler/tangentspaces at commit
fc7b71fb7578bad391fd1464ac25b339535d8dc2, MIT, unmodified and chained as its own minimal_example.py
chains it. Strictly bivariate, so the cross-section is swept over its N(N-1) ordered pairs.
"""
# tau and Q come from its own lag_select and false_nearest_neighbors, run per series; the rest are
# its released settings: fraction_train=0.8, lib_length=-1, use_mutual_info=False.
from __future__ import annotations

import sys
import time
import warnings
import os
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_VENDOR = Path(os.environ.get("MIRAGEBENCH_VENDOR_DIR", _ROOT / "vendor")).resolve()
VENDOR_PY = _VENDOR / "tangentspaces" / "python"

# The method's own scalar is a cosine similarity, so its worst value is -1, not a middling 0.
WORST = -1.0

# The released truncation from the repository's own minimal_example.py.
TRUNCATE_EARLIEST = 100


def _prepare_series(signal: np.ndarray) -> tuple[int, int, np.ndarray, np.ndarray]:
    """One series through the repository's own embedding selection, run once per series."""
    from utils import (delay_embed, discrete_velocity, false_nearest_neighbors,
                       lag_select)
    s = np.asarray(signal, dtype=float).reshape(-1, 1)
    tau = int(lag_select(s, theta=0.5))
    q = int(false_nearest_neighbors(s, tau))
    state = delay_embed(s, tau, q)
    dstate = delay_embed(discrete_velocity(s), tau, q)
    return tau, q, state, dstate


def run_tsci(X: np.ndarray, max_lag: int, seed: int) -> dict:
    """TSCI over every ordered pair; ``max_lag`` and ``seed`` are accepted but unused."""
    if str(VENDOR_PY) not in sys.path:
        sys.path.insert(0, str(VENDOR_PY))
    from tsci import tsci_nn

    X = np.asarray(X, dtype=float)
    n = X.shape[1]
    t0 = time.time()

    score = np.full((n, n), WORST, dtype=float)
    taus, qs, prepared = [], [], []
    n_failed_pairs = 0
    n_nonfinite = 0
    prep_errors = []

    with warnings.catch_warnings():
        # false_nearest_neighbors warns rather than raises at Q_max; released behaviour, kept.
        warnings.simplefilter("ignore")

        for c in range(n):
            try:
                tau, q, state, dstate = _prepare_series(X[:, c])
            except Exception as exc:
                prep_errors.append(f"{c}: {type(exc).__name__}")
                taus.append(-1); qs.append(-1); prepared.append(None)
                continue
            taus.append(tau); qs.append(q); prepared.append((state, dstate))

        for j in range(n):
            for i in range(n):
                if i == j or prepared[j] is None or prepared[i] is None:
                    continue
                x_state, dx_state = prepared[j]           # x is the source j, y the target i
                y_state, dy_state = prepared[i]
                length = min(x_state.shape[0], y_state.shape[0]) - TRUNCATE_EARLIEST
                if length < 50:
                    n_failed_pairs += 1
                    continue
                try:
                    # Upstream returns (X -> Y, Y -> X), so the first element is j -> i and no
                    # flip belongs here; tsci.py:110, docstring at :33, sibling tsci_torch at :252.
                    r_x2y, _r_y2x = tsci_nn(
                        x_state[-length:], y_state[-length:],
                        dx_state[-length:], dy_state[-length:],
                        fraction_train=0.8, lib_length=-1, use_mutual_info=False)
                except Exception:
                    n_failed_pairs += 1
                    continue
                v = float(np.mean(np.asarray(r_x2y, dtype=float)))
                if not np.isfinite(v):
                    n_nonfinite += 1
                    continue                              # stays at the method's own worst value
                score[j, i] = v

    # Not a scored pair: the worst value keeps a self-edge out of any ranking or budget.
    np.fill_diagonal(score, WORST)

    assert score.shape == (n, n), f"pair_score is {score.shape}, expected {(n, n)}"
    assert np.all(np.isfinite(score)), "pair_score carries a non-finite entry"

    meta = {
        # No lag index: tau is an embedding lag, not an attributed one, so the lag array is zeros.
        "no_lag_index": True,
        # No published threshold, so the set is left empty and the scorer applies the budget.
        "no_native_threshold": True,
        "selected_rule": "none published by the method; operating point is the shared truth-free "
                         "budget, applied by the scorer",
        "commit": "fc7b71fb7578bad391fd1464ac25b339535d8dc2",
        "fraction_train": 0.8, "lib_length": -1, "use_mutual_info": False,
        "lag_select_theta": 0.5,
        # Called at its released defaults (fnn_tol=0.01, Q_max=20, rho=17.0).
        "fnn_tol": "released default 0.01",
        "tau_per_series": taus, "Q_per_series": qs,
        "truncate_earliest": TRUNCATE_EARLIEST,
        "n_ordered_pairs": n * (n - 1),
        "n_failed_pairs": n_failed_pairs, "n_nonfinite_pairs": n_nonfinite,
        "worst_value_for_failure": WORST,
        "prep_errors": prep_errors[:20],
        "seed_used": False, "max_lag_used": False,
        "elapsed_adapter_s": round(time.time() - t0, 2),
    }
    return {"pair_score": score,
            "lag_argmax": np.zeros((n, n), dtype=int),
            "selected": np.zeros((n, n), dtype=bool),
            "meta": meta}
