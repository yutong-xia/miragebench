"""Seeded semi-synthetic spatio-temporal SCM generator: a spatial topology, a sparse lagged DAG
over (node, lag) pairs, a stable VAR or nonlinear rollout, and ``H`` latent AR(1) common
causes scaled by ``confounding_strength``. Ground truth is returned as ``(source, target, lag)``
edges in the ``candidates.Edge`` language and is unchanged by the latent term.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .candidates import Edge


@dataclass
class STSCM:
    """A sampled SCM: ``data`` (n_timesteps, n_nodes), ``true_edges`` as ``(source, target, lag)``
    with lag >= 1, ``positions`` (n_nodes, 2), symmetric 0/1 ``adjacency`` and Euclidean
    ``distances`` (n_nodes, n_nodes), ``coeffs`` per true edge, and ``meta`` (resolved knobs, seed).
    """

    data: np.ndarray
    true_edges: Set[Edge]
    positions: np.ndarray
    adjacency: np.ndarray
    distances: np.ndarray
    coeffs: Dict[Edge, float] = field(default_factory=dict)
    meta: Dict = field(default_factory=dict)
    # Latent-confounding ground truth, keyed by (latent, node). Analysis only, never seen by a method.
    latent_series: Optional[np.ndarray] = None
    confounded_groups: Dict[int, List[int]] = field(default_factory=dict)
    confounder_loadings: Dict[Tuple[int, int], float] = field(default_factory=dict)
    confounder_lags: Dict[Tuple[int, int], int] = field(default_factory=dict)
    # Untruncated latent matrix: data row t reads latent index t + burn_in + max_lag - d.
    latent_series_full: Optional[np.ndarray] = None


def _build_spatial_structure(
    rng: np.random.Generator, n_nodes: int, neighbor_radius: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random node placement -> pairwise distances -> radius-based symmetric adjacency."""
    positions = rng.uniform(0.0, 1.0, size=(n_nodes, 2))
    diff = positions[:, None, :] - positions[None, :, :]
    distances = np.sqrt((diff**2).sum(axis=-1))
    adjacency = (distances <= neighbor_radius).astype(int)
    np.fill_diagonal(adjacency, 0)
    return positions, distances, adjacency


def generate_st_scm(
    *,
    n_nodes: int = 5,
    max_lag: int = 3,
    n_timesteps: int = 600,
    edge_density: float = 0.25,
    spatial_neighbor_radius: float = 0.45,
    spatial_edge_bonus: float = 0.6,
    coef_low: float = 0.2,
    coef_high: float = 0.5,
    noise_std: float = 1.0,
    spectral_cap: float = 0.9,
    burn_in: int = 200,
    alignment: str = "aligned",
    alignment_frac: float = 0.5,
    dgp: str = "linear",
    nonlinearity: str = "tanh",
    coef_clip: float = 0.5,
    # --- Latent-confounding knobs -------------------------------
    confounding_strength: float = 0.0,   # `c >= 0`; 0 recovers the confounder-free generator
    n_latent: Optional[int] = None,      # `H`; None -> ceil(0.25 * n_nodes)
    group_size: int = 3,                 # `g`; nodes driven by each latent
    latent_rho: float = 0.5,             # AR(1) coefficient of each latent (stationary)
    confounder_loading_low: float = 0.3, # |b| lower bound (signed loading magnitude)
    confounder_loading_high: float = 0.6,# |b| upper bound
    seed: int = 0,
) -> STSCM:
    """Sample a fresh seeded ST-SCM. ``alignment``: ``aligned`` | ``misaligned`` | ``mixed``.
    ``dgp``: ``linear`` | ``nonlinear``. ``spectral_cap`` bounds the companion
    spectral radius; ``confounding_strength`` scales the latent channel added to the series.
    """
    if n_nodes < 2:
        raise ValueError(f"n_nodes must be >= 2 for a non-trivial graph, got {n_nodes}")
    if max_lag < 1:
        raise ValueError(f"max_lag must be >= 1, got {max_lag}")
    if alignment not in ("aligned", "misaligned", "mixed"):
        raise ValueError(
            f"alignment must be 'aligned' | 'misaligned' | 'mixed', got '{alignment}'")
    if not 0.0 <= alignment_frac <= 1.0:
        raise ValueError(f"alignment_frac must be in [0, 1], got {alignment_frac}")
    if dgp not in ("linear", "nonlinear"):
        raise ValueError(f"dgp must be 'linear' | 'nonlinear', got '{dgp}'")
    if confounding_strength < 0:
        raise ValueError(f"confounding_strength (c) must be >= 0, got {confounding_strength}")
    if not -1.0 < latent_rho < 1.0:
        raise ValueError(f"latent_rho must be in (-1, 1) for stationarity, got {latent_rho}")
    rng = np.random.default_rng(seed)

    # Spatial topology: a random unit-square placement.
    positions, distances, adjacency = _build_spatial_structure(
        rng, n_nodes, spatial_neighbor_radius
    )

    # Sample the true lagged graph; ``alignment`` decides which pairs get the edge-probability bonus.
    off_diag = [(s, t) for s in range(n_nodes) for t in range(n_nodes) if s != t]
    neighbor_pairs = [(s, t) for (s, t) in off_diag if adjacency[s, t] == 1]
    non_neighbor_pairs = [(s, t) for (s, t) in off_diag if adjacency[s, t] == 0]
    if alignment == "aligned":
        boosted = set(neighbor_pairs)
    elif alignment == "misaligned":
        n_boost = min(len(neighbor_pairs), len(non_neighbor_pairs))
        idx = rng.choice(len(non_neighbor_pairs), size=n_boost, replace=False) \
            if non_neighbor_pairs and n_boost > 0 else []
        boosted = set(non_neighbor_pairs[i] for i in idx)
    else:  # mixed: a fraction of boosted pairs are near (neighbors), the rest far (non-neighbors).
        # Split the boosted set alignment_frac near / (1 - alignment_frac) far.
        n_total = len(neighbor_pairs)
        n_near = int(round(alignment_frac * n_total))
        n_near = min(n_near, len(neighbor_pairs))
        n_far = min(n_total - n_near, len(non_neighbor_pairs))
        near_idx = rng.choice(len(neighbor_pairs), size=n_near, replace=False) \
            if neighbor_pairs and n_near > 0 else []
        far_idx = rng.choice(len(non_neighbor_pairs), size=n_far, replace=False) \
            if non_neighbor_pairs and n_far > 0 else []
        boosted = set(neighbor_pairs[i] for i in near_idx) \
            | set(non_neighbor_pairs[i] for i in far_idx)

    true_edges: Set[Edge] = set()
    coeffs: Dict[Edge, float] = {}
    for lag in range(1, max_lag + 1):
        for src in range(n_nodes):
            for tgt in range(n_nodes):
                is_self = src == tgt
                in_boosted = is_self or ((src, tgt) in boosted)
                p = edge_density + (spatial_edge_bonus if in_boosted else 0.0)
                p = float(np.clip(p, 0.0, 0.95))
                if rng.random() < p:
                    sign = 1.0 if rng.random() < 0.5 else -1.0
                    mag = rng.uniform(coef_low, coef_high)
                    edge = (src, tgt, lag)
                    true_edges.add(edge)
                    coeffs[edge] = sign * mag

    # Assemble lag coefficient matrices A_lag where data[t, tgt] += A_lag[tgt, src] * f(data[t-lag, src]).
    A = np.zeros((max_lag, n_nodes, n_nodes))
    for (src, tgt, lag), c in coeffs.items():
        A[lag - 1, tgt, src] = c

    # Enforce stationarity on the VAR(p) companion spectral radius. One division by cap/radius does
    # not set the new radius to cap (the companion's identity sub-blocks do not scale), so rescale
    # and re-measure until it is under the cap.
    total_scale = 1.0
    radius = _spectral_radius(_companion_matrix(A))
    sampled_radius = float(radius)
    for _ in range(64):
        if radius <= spectral_cap or radius == 0:
            break
        step = (spectral_cap / radius) * 0.95  # 5% margin so the result lands strictly under the cap
        A *= step
        total_scale *= step
        radius = _spectral_radius(_companion_matrix(A))
    if total_scale != 1.0:
        for e in coeffs:
            coeffs[e] *= total_scale

    # Hard per-coefficient clip after rescaling; it only reduces magnitudes, so it cannot re-amplify.
    if coef_clip is not None and coef_clip > 0:
        A = np.clip(A, -coef_clip, coef_clip)
        for e in coeffs:
            coeffs[e] = float(np.clip(coeffs[e], -coef_clip, coef_clip))
    radius = _spectral_radius(_companion_matrix(A))

    def _f(v: np.ndarray) -> np.ndarray:
        if dgp == "linear":
            return v
        if nonlinearity == "cube":
            return np.tanh(v) ** 3  # bounded cubic-like saturation
        return np.tanh(v)  # default saturating nonlinearity (bounded -> stable)

    total = n_timesteps + burn_in + max_lag

    # Latent confounders: H stationary AR(1) drivers, each on a random node group with a per-member
    # signed loading b and lag d, added as c * sum_h b_{h,j} * U_h[t - d]. `true_edges` is untouched.
    H = int(np.ceil(0.25 * n_nodes)) if n_latent is None else int(n_latent)
    H = max(0, H)
    latent_full = np.zeros((H, total))            # H x total (analysis only)
    confounded_groups: Dict[int, List[int]] = {}
    confounder_loadings: Dict[Tuple[int, int], float] = {}
    confounder_lags: Dict[Tuple[int, int], int] = {}
    if confounding_strength > 0 and H > 0:
        g = max(1, min(group_size, n_nodes))
        for h in range(H):
            u = np.zeros(total)
            eta = rng.normal(0.0, 1.0, size=total)
            for t in range(1, total):
                u[t] = latent_rho * u[t - 1] + eta[t]
            latent_full[h] = u
            group = sorted(rng.choice(n_nodes, size=g, replace=False).tolist())
            confounded_groups[h] = group
            for j in group:
                sign = 1.0 if rng.random() < 0.5 else -1.0
                b = sign * rng.uniform(confounder_loading_low, confounder_loading_high)
                d = int(rng.integers(1, max_lag + 1))  # lag in 1..L -> a *lagged* cross-correlation
                confounder_loadings[(h, j)] = float(b)
                confounder_lags[(h, j)] = d
        node_drivers: Dict[int, List[Tuple[int, float, int]]] = {j: [] for j in range(n_nodes)}
        for (h, j), b in confounder_loadings.items():
            node_drivers[j].append((h, b, confounder_lags[(h, j)]))
    else:
        node_drivers = {j: [] for j in range(n_nodes)}

    series = np.zeros((total, n_nodes))
    series[:max_lag] = rng.normal(0.0, noise_std, size=(max_lag, n_nodes))
    for t in range(max_lag, total):
        # Forcing = lagged coupling + confounder channel + noise, identical in both DGP modes.
        val = rng.normal(0.0, noise_std, size=n_nodes)
        for lag in range(1, max_lag + 1):
            val += A[lag - 1] @ _f(series[t - lag])
        if confounding_strength > 0 and H > 0:
            for j in range(n_nodes):
                acc = 0.0
                for (h, b, d) in node_drivers[j]:
                    if t - d >= 0:
                        acc += b * latent_full[h, t - d]
                val[j] += confounding_strength * acc
        series[t] = val

    data = series[burn_in + max_lag :]  # drop warm-up
    latent_series = latent_full[:, burn_in + max_lag :] if H > 0 else None  # align to `data`
    assert data.shape == (n_timesteps, n_nodes)
    if not np.all(np.isfinite(data)):
        # Raise rather than emit NaN/Inf data that would corrupt downstream tests.
        raise FloatingPointError(
            f"semi-synthetic ST-SCM diverged (non-finite data) at seed={seed}, "
            f"dgp={dgp}, alignment={alignment}, density={edge_density}, N={n_nodes}. "
            f"Lower edge_density/coef range or spectral_cap."
        )

    regime = "linear-gaussian-var" if dgp == "linear" else f"nonlinear-{nonlinearity}"

    meta = {
        "generator": "semi-synthetic-scm",
        "regime": regime,
        "dgp": dgp,
        "nonlinearity": nonlinearity if dgp == "nonlinear" else None,
        "alignment": alignment,
        "alignment_frac": float(alignment_frac) if alignment == "mixed" else None,
        "n_nodes": n_nodes,
        "max_lag": max_lag,
        "n_timesteps": n_timesteps,
        "edge_density": edge_density,
        "spatial_neighbor_radius": spatial_neighbor_radius,
        "spatial_edge_bonus": spatial_edge_bonus,
        "coef_low": coef_low,
        "coef_high": coef_high,
        "coef_clip": coef_clip,
        "noise_std": noise_std,
        "spectral_cap": spectral_cap,
        "burn_in": burn_in,
        "seed": seed,
        "n_true_edges": len(true_edges),
        "sampled_spectral_radius": sampled_radius,       # before stabilization
        "stabilized_spectral_radius": float(radius),     # after stabilization + clip (< cap)
        "data_abs_max": float(np.max(np.abs(data))),
        "confounding_strength": float(confounding_strength),
        "n_latent": int(H),
        "group_size": int(group_size),
        "effective_group_size": int(max(1, min(group_size, n_nodes))) if (confounding_strength > 0 and (int(np.ceil(0.25 * n_nodes)) if n_latent is None else int(n_latent)) > 0) else 0,
        "latent_rho": float(latent_rho),
        "confounder_loading_low": float(confounder_loading_low),
        "confounder_loading_high": float(confounder_loading_high),
        "n_confounded_pairs": _count_confounded_pairs(confounded_groups),
    }
    return STSCM(
        data=data,
        true_edges=true_edges,
        positions=positions,
        adjacency=adjacency,
        distances=distances,
        coeffs=coeffs,
        meta=meta,
        latent_series=latent_series,
        confounded_groups=confounded_groups,
        confounder_loadings=confounder_loadings,
        confounder_lags=confounder_lags,
        latent_series_full=latent_full if H > 0 else None,
    )


def _count_confounded_pairs(confounded_groups: Dict[int, List[int]]) -> int:
    """Number of distinct unordered node pairs that share at least one confounding latent."""
    pairs: Set[Tuple[int, int]] = set()
    for group in confounded_groups.values():
        for a in range(len(group)):
            for b in range(a + 1, len(group)):
                lo, hi = sorted((group[a], group[b]))
                pairs.add((lo, hi))
    return len(pairs)


def _companion_matrix(A: np.ndarray) -> np.ndarray:
    """Build the VAR(p) companion matrix from lag coefficient matrices A of shape (p, N, N)."""
    p, n, _ = A.shape
    top = np.hstack([A[lag] for lag in range(p)])  # (N, N*p)
    if p == 1:
        return top
    bottom = np.hstack([np.eye(n * (p - 1)), np.zeros((n * (p - 1), n))])
    return np.vstack([top, bottom])


def _spectral_radius(M: np.ndarray) -> float:
    if M.size == 0:
        return 0.0
    eig = np.linalg.eigvals(M)
    return float(np.max(np.abs(eig)))
