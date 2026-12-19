"""oCSE through `causationentropy`, the package maintained by the group that introduced the method.

Separate from worker.py because the package needs numpy<2 and matplotlib<3.9. Settings:
method="standard", information="gaussian", max_lag from the cell, and the package's own released
alphas and n_shuffles, none passed here.
"""
# oCSE is the released `causationentropy` package (MIT,
# https://github.com/Center-For-Complex-Systems-Science/causationentropy) at commit
# ae9868f36d2b315afd68a596fa59d1fd2ef39a70, called as published. It is neither vendored nor
# redistributed here and is not our contribution; only this adapter is ours.
from __future__ import annotations

import inspect

import numpy as np


def run_ocse(X: np.ndarray, max_lag: int, seed: int) -> dict:
    """oCSE. The selected edges' causation entropy is the pair score; the selection is its set."""
    import causationentropy
    from causationentropy.core import __version__ as ce_core_version
    from causationentropy.core.discovery import discover_network

    X = np.asarray(X, dtype=float)
    n = X.shape[1]

    # No standardization: the Gaussian estimator is invariant to a per-column affine rescaling.
    G = discover_network(X, method="standard", information="gaussian", max_lag=int(max_lag))

    # An edge runs source -> target, read as [cause, effect] with no transpose; add_edge takes the
    # lagged cause first, causationentropy/core/discovery.py:232 and :268, over the lagged
    # predictor columns built at :178-182 against the target column at :192 and :195.
    # Nodes are named "X{index}" for an ndarray input (discovery.py:168), so the index is read
    # from the name rather than from iteration order.
    names = [f"X{i}" for i in range(n)]
    idx = {name: k for k, name in enumerate(names)}
    missing = set(G.nodes) - set(idx)
    if missing:
        raise RuntimeError(f"oCSE returned unexpected node labels: {sorted(missing)[:5]}")

    # Per ordered pair, the largest causation entropy and the lag that attained it.
    best_cmi: dict = {}
    best_lag: dict = {}
    # Unreduced: the entropy at every lag with an edge, so the maximizing set survives downstream.
    lag_scores = np.full((n, n, int(max_lag)), np.nan, dtype=float)
    lagged_selected = np.zeros((n, n, int(max_lag)), dtype=bool)
    n_edges = 0
    n_nonfinite = 0
    for u, v, d in G.edges(data=True):
        j, i = idx[u], idx[v]
        n_edges += 1
        c = float(d.get("cmi", np.nan))
        tau = int(d.get("lag", 0))
        if not np.isfinite(c):
            # NaN when a conditional covariance block goes singular: kept in ``selected``,
            # scored at the worst value because it carries no usable number.
            n_nonfinite += 1
            continue
        if 1 <= tau <= int(max_lag):
            prev = lag_scores[j, i, tau - 1]
            # A MultiDiGraph can carry several edges per (pair, lag); the strongest is its value.
            lag_scores[j, i, tau - 1] = c if not np.isfinite(prev) else max(prev, c)
            lagged_selected[j, i, tau - 1] = True
        if j not in best_cmi.setdefault(i, {}) or c > best_cmi[i][j]:
            best_cmi.setdefault(i, {})[j] = c
            best_lag.setdefault(i, {})[j] = tau

    observed = [c for row in best_cmi.values() for c in row.values()]
    if observed:
        worst = float(min(observed))
        worst_rule = "min over the observed cmi of the selected edges"
    else:
        worst = 0.0
        worst_rule = "0.0, because the method selected nothing on this cell"

    pair_score = np.full((n, n), worst, dtype=float)
    lag_argmax = np.zeros((n, n), dtype=int)
    selected = np.zeros((n, n), dtype=bool)
    for u, v, _d in G.edges(data=True):
        selected[idx[u], idx[v]] = True
    for i, row in best_cmi.items():
        for j, c in row.items():
            pair_score[j, i] = c
            lag_argmax[j, i] = best_lag[i][j]

    if pair_score.shape != (n, n) or lag_argmax.shape != (n, n) or selected.shape != (n, n):
        raise RuntimeError("oCSE adapter produced a matrix of the wrong shape")
    if not np.isfinite(pair_score).all():
        raise RuntimeError("oCSE adapter produced a non-finite pair score")

    # discover_network hardcodes ``default_rng(42)`` (discovery.py:151) and exposes no
    # random_state, so the cell's run index cannot reach its permutation test; the meta records it.
    seed_accepted = "random_state" in inspect.signature(discover_network).parameters
    defaults = {k: v.default for k, v in inspect.signature(discover_network).parameters.items()}
    return {
        "pair_score": pair_score,
        "lag_argmax": lag_argmax,
        "lag_scores": lag_scores,
        "lagged_selected": lagged_selected,
        "selected": selected,
        "meta": {
            "package": "causationentropy",
            "package_version": getattr(causationentropy, "__version__", "unknown"),
            "core_version": ce_core_version,
            "commit": "ae9868f36d2b315afd68a596fa59d1fd2ef39a70",
            "variant": "standard",
            "estimator": "gaussian",
            "alpha_forward": float(defaults["alpha_forward"]),
            "alpha_backward": float(defaults["alpha_backward"]),
            "n_shuffles": int(defaults["n_shuffles"]),
            "alphas_are_package_defaults": True,
            "seed_is_internal_fixed": not seed_accepted,
            "internal_rng_seed": 42,
            "run_index_seed_ignored": int(seed),
            "orientation": "edge source -> target, read directly as [cause, effect]",
            "worst_value": worst,
            "worst_value_rule": worst_rule,
            "n_selected_edges": int(n_edges),
            "n_nonfinite_cmi": int(n_nonfinite),
        },
    }
