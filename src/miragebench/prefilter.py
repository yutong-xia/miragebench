"""The deterministic candidate prior: a per-edge score from observed metadata only.

Priors: ``adjacency`` (spatial topology and lag, from metadata only) or ``marginal`` (absolute
lagged cross-correlation of the raw series). Ground-truth edges never reach this module.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .candidates import Edge


def adjacency_prior_score(
    edge: Edge,
    adjacency: np.ndarray,
    distances: np.ndarray,
    max_lag: int,
    distance_eps: float = 1e-6,
    short_lag_weight: float = 0.1,
) -> float:
    """Deterministic spatial-prior score for one candidate edge, from metadata only."""
    src, tgt, lag = edge
    if src == tgt:
        adj = 1.0
        inv_d = 1.0 / distance_eps
    else:
        adj = float(adjacency[src, tgt])
        inv_d = 1.0 / (float(distances[src, tgt]) + distance_eps)
    return adj + inv_d + short_lag_weight * (max_lag - lag + 1)


def _lagged_abs_corr(data: np.ndarray, src: int, tgt: int, lag: int) -> float:
    """|corr(X_src^{t-lag}, X_tgt^t)| over aligned samples (the marginal association screen)."""
    n_t = data.shape[0]
    if lag >= n_t:
        return 0.0
    x = data[: n_t - lag, src]
    y = data[lag:, tgt]
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(abs(np.corrcoef(x, y)[0, 1]))


def marginal_screen_score(edge: Edge, data: np.ndarray) -> float:
    """Marginal lagged-association score: absolute lagged cross-correlation of the raw series."""
    src, tgt, lag = edge
    return _lagged_abs_corr(data, src, tgt, lag)


def lagged_correlation_screen(
    candidate_edges: List[Edge], data: np.ndarray
) -> List[float]:
    """``|corr(X_i^{t-lag}, X_j^t)|`` for every candidate edge."""
    return [marginal_screen_score(e, data) for e in candidate_edges]


def prior_scores(
    candidate_edges: List[Edge],
    *,
    prefilter: str,
    adjacency: np.ndarray,
    distances: np.ndarray,
    max_lag: int,
    data: Optional[np.ndarray] = None,
    distance_eps: float = 1e-6,
    short_lag_weight: float = 0.1,
) -> List[float]:
    """Deterministic prior score per candidate, by prefilter type."""
    if prefilter == "adjacency":
        return [
            adjacency_prior_score(e, adjacency, distances, max_lag, distance_eps, short_lag_weight)
            for e in candidate_edges
        ]
    if prefilter == "marginal":
        if data is None:
            raise ValueError("prefilter='marginal' requires the series data")
        return [marginal_screen_score(e, data) for e in candidate_edges]
    raise ValueError(f"unknown prefilter '{prefilter}'; expected adjacency | marginal")


def prescreen_candidate_edges(
    scm,
    candidate_edges: Sequence[Edge],
    *,
    top_k: Optional[int] = None,
    top_frac: Optional[float] = None,
    tau_min: int = 1,
    keep_self_links: bool = True,
) -> Tuple[List[Edge], Dict]:
    """Truth-free marginal ranking of ``candidate_edges`` by absolute lagged cross-correlation,
    never reading ``scm.true_edges``, returning the surviving candidate edge list. ``top_k`` sets
    the survivor count, ``top_frac`` sets it as a fraction of the candidate space, and ``top_k``
    wins if both are given."""
    cands = list(candidate_edges)
    n_cand = len(cands)
    if top_k is None and top_frac is None:
        raise ValueError("prescreen_candidate_edges needs top_k or top_frac")
    if top_k is None:
        k = max(1, int(round(float(top_frac) * n_cand)))
    else:
        k = max(0, int(top_k))

    scores = np.asarray(lagged_correlation_screen(cands, scm.data), dtype=float)

    n_nodes = scm.data.shape[1]
    max_lag = int(scm.meta["max_lag"])
    forced: set = set()
    if keep_self_links:
        for j in range(n_nodes):
            for tau in range(max(1, tau_min), max_lag + 1):
                forced.add((j, j, tau))

    order = list(np.argsort(-scores))
    kept_idx = set(order[:k])
    kept_edges: set = set(forced)
    for i in kept_idx:
        e = tuple(cands[i])
        if e[2] >= max(1, tau_min):
            kept_edges.add(e)

    survivors = [e for e in cands if e in kept_edges]
    audit = {
        "prescreen": "marginal_topk",
        "top_k": k if top_k is not None else None,
        "top_frac": float(top_frac) if top_frac is not None else None,
        "resolved_k": k,
        "n_candidates": n_cand,
        "n_survivors": len(survivors),
        "n_forced_self_links": len(forced),
        "tau_min": int(tau_min),
        "max_lag": max_lag,
    }
    return survivors, audit
