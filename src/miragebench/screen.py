"""FDR-controlled, confounding-aware conditional screens over the lagged-edge set.

Each selector takes an ``STSCM`` and a candidate edge list and returns a ``ScreenResult``: the
selected ``(source, target, lag)`` edges, a per-edge statistic record, and the resolved knobs.
``SCREEN_REGISTRY`` at the foot of the module maps a config name to each one.
"""

# Reference code: knockpy (Spector & Janson, MIT license, https://github.com/amspector100/knockpy)
# supplies the model-X knockoff sampler where importable; otherwise the Gaussian sampler and the
# knockoff+ threshold here restate Barber & Candes 2015 and Candes, Fan, Janson & Lv (JRSS-B 2018),
# with time-series knockoffs after TSKI (Chi, Fan, Ing & Lv, JASA 2025; arXiv:2112.09851). The
# spectral screen restates the doubly-debiased lasso (Guo, Cevid & Buhlmann, AoS 2022; reference
# implementation: the CRAN DDL R package), the Cevid & Buhlmann spectral transformation, and the
# desparsified lasso (Zhang & Zhang 2014; van de Geer et al. 2014; Javanmard & Montanari 2014).
# Lasso fits use scikit-learn (BSD).

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .candidates import Edge


def _lagged_column(data: np.ndarray, node: int, lag: int) -> np.ndarray:
    """X_node^{t-lag} aligned to present time t (NaN in the first ``lag`` rows)."""
    n_t = data.shape[0]
    col = np.full(n_t, np.nan)
    if lag == 0:
        return data[:, node].copy()
    col[lag:] = data[: n_t - lag, node]
    return col


def candidate_sources_for_target(
    target: int,
    *,
    n_nodes: int,
    max_lag: int,
    distances: Optional[np.ndarray] = None,
    prune_k: Optional[int] = None,
) -> List[Edge]:
    """Admissible lagged sources ``(j, target, lag)`` for one target; ``prune_k`` restricts them to
    the k nearest spatial neighbours plus the target's own history. Topology is never ground truth."""
    if prune_k is None or distances is None or prune_k >= n_nodes - 1:
        src_nodes = list(range(n_nodes))
    else:
        d = distances[target].copy()
        d[target] = np.inf
        nearest = list(np.argsort(d)[:prune_k])
        src_nodes = sorted(set(nearest) | {target})
    edges: List[Edge] = []
    for lag in range(1, max_lag + 1):
        for j in src_nodes:
            edges.append((j, target, lag))
    return edges


def _build_design(
    data: np.ndarray, target: int, sources: Sequence[Edge]
) -> Tuple[np.ndarray, np.ndarray]:
    """Aligned, standardized ``(Y, X)`` for one target; NaN rows from lag alignment drop jointly."""
    y = data[:, target].astype(float)
    cols = [_lagged_column(data, j, lag) for (j, _t, lag) in sources]
    X = np.column_stack(cols) if cols else np.empty((len(y), 0))
    mask = np.isfinite(y) & (np.isfinite(X).all(axis=1) if X.shape[1] else True)
    y, X = y[mask], X[mask]

    def _std(v: np.ndarray) -> np.ndarray:
        m, s = v.mean(), v.std()
        return (v - m) / s if s > 1e-12 else v - m

    y = _std(y)
    if X.shape[1]:
        X = np.column_stack([_std(X[:, k]) for k in range(X.shape[1])])
    return y, X


def _gaussian_knockoffs(
    X: np.ndarray, rng: np.random.Generator, method: str = "equicorrelated"
) -> np.ndarray:
    """Second-order Gaussian model-X knockoffs, equicorrelated construction."""
    n, p = X.shape
    if p == 0:
        return X.copy()
    Xc = X - X.mean(axis=0, keepdims=True)
    Sigma = (Xc.T @ Xc) / max(1, n - 1)
    Sigma += 1e-6 * np.eye(p)  # ridge so it is PD even with collinear lagged columns
    # Knockoffs are built on the standardized design, so pick s in correlation scale and map back.
    d = np.sqrt(np.clip(np.diag(Sigma), 1e-12, None))
    R = Sigma / np.outer(d, d)
    eig_min = float(np.linalg.eigvalsh(R).min())
    s_val = float(min(1.0, max(0.0, 2.0 * eig_min)))
    s = s_val * np.ones(p)  # equicorrelated, in correlation scale
    Ds = np.diag(s)
    Rinv = np.linalg.inv(R)
    Xs = Xc / d
    mu_tilde = Xs - Xs @ (Rinv @ Ds)
    cond = 2.0 * Ds - Ds @ Rinv @ Ds
    cond = (cond + cond.T) / 2.0
    # Make the conditional covariance PSD (numerical) before its Cholesky.
    w, V = np.linalg.eigh(cond)
    w = np.clip(w, 0.0, None)
    chol = V @ np.diag(np.sqrt(w))
    Z = rng.standard_normal(size=(n, p))
    Xs_tilde = mu_tilde + Z @ chol.T
    return Xs_tilde * d  # back to the original (standardized-input) scale


def _knockpy_knockoffs(X: np.ndarray, seed: int) -> Optional[np.ndarray]:
    """Reuse knockpy's Gaussian knockoff sampler when importable. None if unavailable."""
    try:
        from knockpy.knockoffs import GaussianSampler  # type: ignore
    except Exception:
        return None
    try:
        n, p = X.shape
        mu = X.mean(axis=0)
        Sigma = np.cov(X, rowvar=False) + 1e-6 * np.eye(p)
        sampler = GaussianSampler(X=X, mu=mu, Sigma=Sigma, method="sdp")
        return np.asarray(sampler.sample_knockoffs())
    except Exception:
        return None


def _importance_W(
    y: np.ndarray, X: np.ndarray, Xk: np.ndarray, statistic: str, seed: int
) -> np.ndarray:
    """Flip-sign importance ``W_j = Z_j - Z~_j`` on the augmented design ``[X, X~]``, with ``Z``
    either the lasso coefficient magnitude (``statistic='lasso'``) or ``|marginal correlation|``."""
    p = X.shape[1]
    if p == 0:
        return np.zeros(0)
    aug = np.column_stack([X, Xk])
    if statistic == "marginal":
        ycen = y - y.mean()
        denom = np.linalg.norm(ycen) + 1e-12
        z = np.abs((aug - aug.mean(axis=0)).T @ ycen) / denom
    else:  # lasso
        import inspect
        from sklearn.linear_model import LassoCV

        alpha_kw = ({"n_alphas": 20} if "n_alphas" in inspect.signature(LassoCV).parameters
                    else {"alphas": 20})
        model = LassoCV(cv=3, max_iter=5000, random_state=seed, **alpha_kw)
        model.fit(aug, y)
        z = np.abs(model.coef_)
    return z[:p] - z[p:]


def knockoff_plus_threshold(W: np.ndarray, q: float, offset: int = 1) -> float:
    """Knockoff+ threshold ``T = min{t in |W| : (offset + #{W_j <= -t}) / max(1, #{W_j >= t}) <= q}``,
    or ``+inf`` (select nothing). ``offset=1`` is the knockoff+ rule, ``offset=0`` the plain one."""
    if W.size == 0:
        return np.inf
    ts = np.sort(np.unique(np.abs(W[W != 0])))
    for t in ts:
        num = offset + np.sum(W <= -t)
        den = max(1, np.sum(W >= t))
        if num / den <= q:
            return float(t)
    return np.inf


@dataclass
class ScreenResult:
    """Output of a screen: the selected lagged-edge set plus per-edge statistics and audit."""

    selected_edges: List[Edge]
    method: str
    per_edge: List[Dict] = field(default_factory=list)  # edge, statistic, threshold, selected
    n_candidates: int = 0
    meta: Dict = field(default_factory=dict)


# The conditional knockoff screen, per target, aggregated over the whole edge set.


def knockoff_screen(
    scm,
    candidate_edges: Sequence[Edge],
    *,
    q: float = 0.1,
    statistic: str = "lasso",
    n_subsample_blocks: int = 1,
    block_frac: float = 1.0,
    prune_k: Optional[int] = None,
    aggregate: str = "knockoff_plus",
    use_knockpy: str = "auto",
    seed: int = 0,
) -> ScreenResult:
    """Conditional time-series-knockoff screen: pools every edge's ``W`` under one global
    knockoff+ threshold. ``aggregate`` names the pooling rule and only ``'knockoff_plus'`` is
    implemented; it is kept as a config knob for forward compatibility."""
    if aggregate != "knockoff_plus":
        raise ValueError(f"aggregate must be 'knockoff_plus', got {aggregate!r}")
    data = scm.data
    n_nodes = data.shape[1]
    max_lag = int(scm.meta["max_lag"])
    distances = getattr(scm, "distances", None)
    cand_set = set(tuple(e) for e in candidate_edges)
    rng = np.random.default_rng(seed)

    backend_used = "fallback_gaussian"
    all_edges: List[Edge] = []
    all_W: List[float] = []

    for target in range(n_nodes):
        sources = candidate_sources_for_target(
            target, n_nodes=n_nodes, max_lag=max_lag,
            distances=distances, prune_k=prune_k,
        )
        sources = [e for e in sources if e in cand_set]
        if not sources:
            continue
        y, X = _build_design(data, target, sources)
        if X.shape[1] == 0 or X.shape[0] <= X.shape[1] + 3:
            continue

        # Block subsampling: average W over blocks to weaken serial dependence (1 block = vanilla).
        W_acc = np.zeros(X.shape[1])
        n = X.shape[0]
        blk = max(X.shape[1] + 5, int(block_frac * n))
        for b in range(max(1, n_subsample_blocks)):
            if n_subsample_blocks > 1 and blk < n:
                start = int(rng.integers(0, n - blk + 1))
                ys, Xs = y[start:start + blk], X[start:start + blk]
            else:
                ys, Xs = y, X
            Xk = None
            if use_knockpy in ("auto", "force"):
                Xk = _knockpy_knockoffs(Xs, seed=seed + b)
                if Xk is not None:
                    backend_used = "knockpy"
                elif use_knockpy == "force":
                    raise ImportError("use_knockpy='force' but knockpy is not importable here.")
            if Xk is None:
                Xk = _gaussian_knockoffs(Xs, rng)
            W_acc += _importance_W(ys, Xs, Xk, statistic, seed=seed + b)
        W = W_acc / max(1, n_subsample_blocks)
        all_edges.extend(sources)
        all_W.extend(W.tolist())

    Wv = np.asarray(all_W)
    # One global knockoff+ threshold over the whole pooled edge set (the joint testing object).
    thr = knockoff_plus_threshold(Wv, q)
    mask = np.isfinite(thr) & (Wv >= thr) if Wv.size else np.zeros(0, dtype=bool)

    selected = [all_edges[i] for i in range(len(all_edges)) if mask[i]]
    per_edge = [{"edge": list(all_edges[i]), "W": float(Wv[i]),
                 "threshold": float(thr), "selected": bool(mask[i])}
                for i in range(len(all_edges))]

    return ScreenResult(
        selected_edges=selected,
        method="knockoff_screen",
        per_edge=per_edge,
        n_candidates=len(cand_set),
        meta={
            "q": q, "statistic": statistic, "aggregate": aggregate,
            "n_subsample_blocks": n_subsample_blocks, "block_frac": block_frac,
            "prune_k": prune_k, "knockoff_backend": backend_used,
            "global_threshold": float(thr), "seed": seed,
        },
    )


def marginal_screen(
    scm,
    candidate_edges: Sequence[Edge],
    *,
    top_frac: Optional[float] = None,
    top_n: Optional[int] = None,
    threshold: Optional[float] = None,
    seed: int = 0,
) -> ScreenResult:
    """Sure Independence Screening (Fan & Lv 2008): keep the top ``|lagged cross-correlation|`` edges
    by ``top_n``, ``top_frac`` (default 0.02), or ``threshold``. No FDR or precision guarantee."""
    from .prefilter import lagged_correlation_screen

    cands = list(candidate_edges)
    scores = np.asarray(lagged_correlation_screen(cands, scm.data))
    if threshold is not None:
        keep_idx = [i for i in range(len(cands)) if scores[i] >= threshold]
    else:
        if top_n is None:
            frac = 0.02 if top_frac is None else top_frac
            top_n = max(1, int(round(frac * len(cands))))
        keep_idx = list(np.argsort(-scores)[:top_n])
    selected = [cands[i] for i in keep_idx]
    keep = set(keep_idx)
    per_edge = [{"edge": list(cands[i]), "score": float(scores[i]), "selected": i in keep}
                for i in range(len(cands))]
    return ScreenResult(
        selected_edges=selected, method="marginal_screen", per_edge=per_edge,
        n_candidates=len(cands),
        meta={"rule": "top_n" if threshold is None else "threshold",
              "top_n": top_n, "top_frac": top_frac, "threshold": threshold, "seed": seed,
              "score": "abs_lagged_corr"},
    )


def stability_selection(
    scm,
    candidate_edges: Sequence[Edge],
    *,
    n_subsamples: int = 50,
    pi_thr: float = 0.6,
    q_select: Optional[int] = None,
    prune_k: Optional[int] = None,
    seed: int = 0,
) -> ScreenResult:
    """Complementary-pairs stability selection (Shah & Samworth 2013): keep an edge whose lasso
    selection frequency over complementary halves exceeds ``pi_thr``; PFER bound in ``meta``."""
    from sklearn.linear_model import lars_path

    data = scm.data
    n_nodes = data.shape[1]
    max_lag = int(scm.meta["max_lag"])
    distances = getattr(scm, "distances", None)
    cand_set = set(tuple(e) for e in candidate_edges)
    rng = np.random.default_rng(seed)

    selected: List[Edge] = []
    per_edge: List[Dict] = []
    pfer_terms: List[float] = []

    for target in range(n_nodes):
        sources = candidate_sources_for_target(
            target, n_nodes=n_nodes, max_lag=max_lag,
            distances=distances, prune_k=prune_k,
        )
        sources = [e for e in sources if e in cand_set]
        if not sources:
            continue
        y, X = _build_design(data, target, sources)
        p = X.shape[1]
        if p == 0 or X.shape[0] <= p + 3:
            continue
        qsel = q_select if q_select is not None else max(1, p // 4)
        counts = np.zeros(p)
        n_halves = 0
        n = X.shape[0]
        for _ in range(n_subsamples):
            perm = rng.permutation(n)
            half = n // 2
            for idx in (perm[:half], perm[half:2 * half]):
                Xs, ys = X[idx], y[idx]
                try:
                    _, _, coefs = lars_path(Xs, ys, method="lasso", max_iter=qsel + 1)
                except Exception:
                    continue
                sel_mask = np.zeros(p, dtype=bool)
                for col in range(coefs.shape[1]):
                    nz = np.nonzero(coefs[:, col])[0]
                    if len(nz) >= qsel:
                        sel_mask[nz[:qsel]] = True
                        break
                else:
                    nz = np.nonzero(coefs[:, -1])[0]
                    sel_mask[nz] = True
                counts += sel_mask
                n_halves += 1
        if n_halves == 0:
            continue
        freq = counts / n_halves
        # MB-2010 / Shah-Samworth PFER bound per target (cited; reported, not re-derived).
        if (2 * pi_thr - 1) > 0:
            pfer_terms.append((qsel ** 2) / ((2 * pi_thr - 1) * p))
        for k, e in enumerate(sources):
            sel = bool(freq[k] >= pi_thr)
            if sel:
                selected.append(e)
            per_edge.append({"edge": list(e), "selection_freq": float(freq[k]),
                             "selected": sel, "target": target})

    pfer_bound = float(np.sum(pfer_terms)) if pfer_terms else float("nan")
    return ScreenResult(
        selected_edges=selected, method="stability_selection", per_edge=per_edge,
        n_candidates=len(cand_set),
        meta={"n_subsamples": n_subsamples, "pi_thr": pi_thr, "q_select": q_select,
              "prune_k": prune_k, "pfer_bound_EV": pfer_bound, "seed": seed},
    )


# Spectral-deconfounding / doubly-debiased-lasso screen, per target, then BH over all edges.


def _spectral_weights(svals: np.ndarray, mode: str = "trim") -> np.ndarray:
    """Per-direction shrinkage factors ``w_k / d_k``, with ``tau = median(d_k)``: ``trim`` caps
    every singular value at ``tau``, ``project`` pulls the leading eigenvalue-ratio spikes
    (Ahn & Horenstein 2013) down to the bulk edge, and ``none`` does nothing."""
    sv = np.asarray(svals, dtype=float)
    nz = sv > 1e-10
    if not np.any(nz):
        return np.ones_like(sv)
    tau = float(np.median(sv[nz]))
    if mode == "trim":
        w = np.minimum(sv, tau)
    elif mode == "none":
        w = sv.copy()
    elif mode == "project":
        w = sv.copy()
        pos = sv[nz]
        kmax = max(1, min(len(pos) - 1, len(pos) // 2))
        if kmax >= 1:
            ratios = pos[:kmax] / np.maximum(pos[1:kmax + 1], 1e-12)
            khat = int(np.argmax(ratios)) + 1
        else:
            khat = 1
        # Shrink the spikes to the largest retained singular value: an exact zero would make the
        # transformed design singular and measure the conditioning rather than the method.
        w[:khat] = pos[khat] if khat < len(pos) else pos[-1]
    else:
        raise ValueError(f"unknown spectral mode '{mode}'; expected trim | none | project")
    factor = np.ones_like(sv)
    factor[nz] = w[nz] / sv[nz]
    return factor


def _spectral_transform(
    X: np.ndarray, y: np.ndarray, mode: str = "trim"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply ``F = U diag(w_k/d_k) U^T`` to ``(X, y)``; returns ``(FX, Fy, factor)``."""
    n, p = X.shape
    if p == 0 or n == 0:
        return X.copy(), y.copy(), np.ones(0)
    U, d, Vt = np.linalg.svd(X, full_matrices=False)
    factor = _spectral_weights(d, mode=mode)
    # F acts as U diag(factor) U^T; apply it via the left singular coordinates (cheap, stable).
    Uty = U.T @ y                      # left-coordinates of y
    Fy = U @ (factor * Uty) + (y - U @ Uty)  # shrink in-span part, leave orthogonal complement
    FX = U @ (np.diag(factor * d) @ Vt)
    return FX, Fy, factor


def _debiased_lasso_pvalues(
    X: np.ndarray, y: np.ndarray, *, seed: int = 0, sigma_floor: float = 1e-8
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Desparsified (debiased) lasso z-stats and two-sided p-values as ``(pvalues, zstats, sigma)``;
    each standard error is the max of the homoskedastic and the robust sandwich form."""
    import inspect
    from math import sqrt
    from sklearn.linear_model import Lasso, LassoCV

    n, p = X.shape
    if p == 0:
        return np.zeros(0), np.zeros(0), float("nan")

    alpha_kw = ({"n_alphas": 30} if "n_alphas" in inspect.signature(LassoCV).parameters
                else {"alphas": 30})
    base = LassoCV(cv=min(5, max(3, n // 20)), max_iter=8000,
                   random_state=seed, **alpha_kw)
    base.fit(X, y)
    beta_hat = base.coef_
    resid = y - X @ beta_hat - base.intercept_
    df = max(1, n - int(np.sum(np.abs(beta_hat) > 1e-12)) - 1)
    sigma2 = float(resid @ resid) / df
    sigma = max(sqrt(max(sigma2, 0.0)), sigma_floor)
    # nodewise lasso penalty: a mild fixed lambda scaled by sqrt(log p / n) (standard choice).
    lam_node = float(np.sqrt(np.log(max(2, p)) / max(1, n)))

    zstats = np.zeros(p)
    pvals = np.ones(p)
    for j in range(p):
        Xj = X[:, j]
        X_minus = np.delete(X, j, axis=1)
        if X_minus.shape[1] == 0:
            zj = Xj.copy()
        else:
            node = Lasso(alpha=lam_node, max_iter=4000)
            node.fit(X_minus, Xj)
            zj = Xj - node.predict(X_minus)  # nodewise residual (the score direction)
        denom = float(zj @ Xj)
        if abs(denom) < 1e-10:
            zstats[j] = 0.0
            pvals[j] = 1.0
            continue
        b_d = beta_hat[j] + float(zj @ resid) / denom
        se_hom = sigma * float(np.linalg.norm(zj)) / abs(denom)
        se_sand = float(np.sqrt(np.sum((zj * resid) ** 2))) / abs(denom)  # robust sandwich SE
        se = max(se_hom, se_sand)
        if se < sigma_floor:
            zstats[j] = 0.0
            pvals[j] = 1.0
            continue
        z = b_d / se
        zstats[j] = z
        pvals[j] = float(erfc_twosided(abs(z)))
    return pvals, zstats, sigma


def erfc_twosided(absz: float) -> float:
    """Two-sided standard-normal tail 2*(1-Phi(|z|)) = erfc(|z|/sqrt(2)), clipped to [0, 1]."""
    from math import erfc, sqrt

    return float(min(1.0, max(0.0, erfc(absz / sqrt(2.0)))))


def spectral_deconfound_screen(
    scm,
    candidate_edges: Sequence[Edge],
    *,
    q: float = 0.1,
    spectral_mode: str = "trim",
    prune_k: Optional[int] = None,
    seed: int = 0,
) -> ScreenResult:
    """Spectral-deconfounding / doubly-debiased-lasso screen: per target, spectrally transform the
    lagged design and debias the lasso to per-edge p-values, then BH at level ``q`` over all edges.
    Valid only while the confounding is pervasive; a latent driving few nodes is not stripped."""
    data = scm.data
    n_nodes = data.shape[1]
    max_lag = int(scm.meta["max_lag"])
    distances = getattr(scm, "distances", None)
    cand_set = set(tuple(e) for e in candidate_edges)
    rng = np.random.default_rng(seed)

    all_edges: List[Edge] = []
    all_p: List[float] = []
    all_z: List[float] = []

    for target in range(n_nodes):
        sources = candidate_sources_for_target(
            target, n_nodes=n_nodes, max_lag=max_lag,
            distances=distances, prune_k=prune_k,
        )
        sources = [e for e in sources if e in cand_set]
        if not sources:
            continue
        y, X = _build_design(data, target, sources)
        if X.shape[1] == 0 or X.shape[0] <= X.shape[1] + 3:
            # Record as non-rejected (p=1) rather than dropping, so the candidate set stays intact for BH.
            for e in sources:
                all_edges.append(e)
                all_p.append(1.0)
                all_z.append(0.0)
            continue
        FX, Fy, _factor = _spectral_transform(X, y, mode=spectral_mode)
        pvals, zstats, _sigma = _debiased_lasso_pvalues(FX, Fy, seed=int(rng.integers(0, 2**31 - 1)))
        for k, e in enumerate(sources):
            all_edges.append(e)
            all_p.append(float(pvals[k]))
            all_z.append(float(zstats[k]))

    # BH over the whole pooled lagged-edge set (the joint FDR control object).
    from .metrics import benjamini_hochberg

    decisions = benjamini_hochberg(all_p, alpha=q) if all_p else []
    selected = [all_edges[i] for i, d in enumerate(decisions) if d]
    per_edge = [
        {"edge": list(all_edges[i]), "p_value": float(all_p[i]),
         "z_stat": float(all_z[i]), "score": -float(all_p[i]), "selected": bool(decisions[i])}
        for i in range(len(all_edges))
    ]
    return ScreenResult(
        selected_edges=selected,
        method="spectral_deconfound_screen",
        per_edge=per_edge,
        n_candidates=len(cand_set),
        meta={"q": q, "spectral_mode": spectral_mode, "prune_k": prune_k, "seed": seed,
              "n_targets_screened": n_nodes},
    )


SCREEN_REGISTRY = {
    "knockoff_screen": knockoff_screen,
    "marginal_screen": marginal_screen,
    "stability_selection": stability_selection,
    "spectral_deconfound_screen": spectral_deconfound_screen,
}
