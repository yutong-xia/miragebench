"""Conditional-independence testing of lagged candidate edges.

``CIEngine`` runs one MCI-style test per candidate edge i^{t-tau} -> j^t through a swappable
``CIBackend``, returning accept / reject / undetermined with the statistic and p-value. Every
raw p-value is kept in ``query_log`` so an FDR rule can be applied post hoc.
"""

# The MCI-style conditioning set and the per-edge lagged test restate the PCMCI construction of
# Runge, Nowack, Kretschmer, Flaxman and Sejdinovic, Science Advances 2019; no code is copied.
# The optional Tigramite backend below instead calls the released package; see its own note.

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from .candidates import Edge

# MCI outcomes, in order: dependence survives conditioning, conditional independence, too few samples.
ACCEPT = "accept"
REJECT = "reject"
UNDETERMINED = "undetermined"


@dataclass
class CIResult:
    """Outcome of one CI test on one candidate edge."""

    edge: Edge
    decision: str
    statistic: float
    p_value: float
    n_effective: int
    conditioning: Tuple[Tuple[int, int], ...]
    n_queries: int = 1
    backend: str = "linear"


class CIBackend(abc.ABC):
    """Conditional-independence backend. Counts every concrete CI query it issues."""

    name: str = "abstract"

    def __init__(self, data: np.ndarray, max_lag: int) -> None:
        self.data = data
        self.max_lag = max_lag
        self.n_ci_queries = 0
        self.query_log: List[Dict] = []

    def column(self, node: int, lag: int) -> np.ndarray:
        """X_node^{t-lag} aligned to present time t (NaN in the first ``lag`` rows)."""
        n_t = self.data.shape[0]
        if lag == 0:
            return self.data[:, node].copy()
        col = np.full(n_t, np.nan)
        col[lag:] = self.data[: n_t - lag, node]
        return col

    @abc.abstractmethod
    def ci_query(
        self,
        source: Tuple[int, int],
        target: Tuple[int, int],
        conditioning: Sequence[Tuple[int, int]],
    ) -> Tuple[float, float, int]:
        """One CI query: ``source`` vs ``target`` given ``conditioning``, all ``(node, lag)`` pairs.

        Returns ``(statistic, p_value, n_effective)`` and records the query exactly once.
        """
        raise NotImplementedError

    def _record_query(
        self,
        source: Tuple[int, int],
        target: Tuple[int, int],
        conditioning: Sequence[Tuple[int, int]],
        statistic: float,
        p_value: float,
        n_effective: int,
    ) -> None:
        self.n_ci_queries += 1
        self.query_log.append(
            {
                "source": list(source),
                "target": list(target),
                "conditioning": [list(c) for c in conditioning],
                "statistic": float(statistic),
                "p_value": float(p_value),
                "n_effective": int(n_effective),
                "backend": self.name,
            }
        )


def _partial_corr(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> Tuple[float, float, int]:
    """Partial correlation of x and y given columns z ``(n_samples, k)``; returns ``(r, p, n)``."""
    if z.size == 0:
        Z = np.empty((len(x), 0))
    else:
        Z = z
    mask = np.isfinite(x) & np.isfinite(y)
    if Z.shape[1] > 0:
        mask &= np.isfinite(Z).all(axis=1)
    x, y = x[mask], y[mask]
    Z = Z[mask]
    n = len(x)
    k = Z.shape[1]
    if n - k - 2 <= 0:
        return 0.0, 1.0, n

    # Standardize before the regression for numerical stability; the partial correlation is invariant.
    def _standardize(v: np.ndarray) -> np.ndarray:
        v = v - v.mean()
        s = v.std()
        return v / s if s > 1e-12 else v

    x = _standardize(x)
    y = _standardize(y)
    if k > 0:
        Z = np.column_stack([_standardize(Z[:, j]) for j in range(k)])

    if k == 0:
        rx, ry = x, y
    else:
        Zc = np.column_stack([np.ones(n), Z])
        beta_x, *_ = np.linalg.lstsq(Zc, x, rcond=None)
        beta_y, *_ = np.linalg.lstsq(Zc, y, rcond=None)
        rx = x - Zc @ beta_x
        ry = y - Zc @ beta_y

    # Degenerate residual: return p=1 rather than dividing by ~0.
    ss_x = float((rx**2).sum())
    ss_y = float((ry**2).sum())
    if not np.isfinite(ss_x) or not np.isfinite(ss_y) or ss_x < 1e-12 or ss_y < 1e-12:
        return 0.0, 1.0, n
    denom = np.sqrt(ss_x) * np.sqrt(ss_y)
    if not np.isfinite(denom) or denom < 1e-12:
        return 0.0, 1.0, n
    r = float((rx * ry).sum() / denom)
    if not np.isfinite(r):
        return 0.0, 1.0, n
    r = float(np.clip(r, -0.999999, 0.999999))

    dof = n - k - 2
    t_stat = r * np.sqrt(dof / (1.0 - r**2))
    p = 2.0 * stats.t.sf(abs(t_stat), dof)
    return r, float(p), n


class LinearPartialCorrBackend(CIBackend):
    """Linear partial-correlation CI backend: one concrete query per candidate edge."""

    name = "linear"

    def ci_query(self, source, target, conditioning):
        x = self.column(*source)
        y = self.column(*target)
        z_cols = [self.column(node, lag) for (node, lag) in conditioning]
        Z = np.column_stack(z_cols) if z_cols else np.empty((len(x), 0))
        r, p, n_eff = _partial_corr(x, y, Z)
        self._record_query(source, target, conditioning, r, p, n_eff)
        return r, p, n_eff


class TigramiteBackend(CIBackend):
    """Tigramite CI backend: ``ci_test`` selects ``parcorr``, ``gpdc`` or ``cmiknn``."""

    # Reused CI engine, not our contribution: Tigramite (Jakob Runge et al.), GPLv3,
    # https://github.com/jakobrunge/tigramite. Provenance is recorded in ``README.md``.
    # Tigramite is called per CI query (``CondIndTest.run_test_raw``), so the conditioning set
    # is the MCI-style set built by the discovery loop and every query is counted here.

    name = "tigramite"

    def __init__(
        self,
        data: np.ndarray,
        max_lag: int,
        ci_test: str = "parcorr",
        sig_samples: int = 500,
        knn: float = 0.2,
        random_seed: int = 0,
    ) -> None:
        super().__init__(data, max_lag)
        self.ci_test = ci_test
        # Lazy import: Tigramite is an optional dependency, imported only when selected.
        try:
            if ci_test == "parcorr":
                from tigramite.independence_tests.parcorr import ParCorr

                self._test = ParCorr(significance="analytic")
            elif ci_test == "gpdc":
                from tigramite.independence_tests.gpdc import GPDC

                self._test = GPDC(significance="analytic")
            elif ci_test == "cmiknn":
                from tigramite.independence_tests.cmiknn import CMIknn

                self._test = CMIknn(
                    significance="shuffle_test",
                    knn=knn,
                    sig_samples=sig_samples,
                    seed=random_seed,
                )
            else:
                raise ValueError(
                    f"unknown tigramite ci_test '{ci_test}'; "
                    "expected one of: parcorr, gpdc, cmiknn"
                )
        except ImportError as exc:  # pragma: no cover - optional-dependency path
            raise ImportError(
                "ci_backend: tigramite requires the 'tigramite' package; install MirageBench's "
                "'pcmci' optional dependency group. Use ci_backend: linear when Tigramite is "
                "unavailable."
            ) from exc

    def ci_query(self, source, target, conditioning):  # pragma: no cover - optional-dependency path
        import numpy as _np

        # run_test_raw takes x, y, z shaped ``(samples, dimension)``; z is None when Z is empty.
        x_col = self.column(*source)
        y_col = self.column(*target)
        z_cols = [self.column(node, lag) for (node, lag) in conditioning]
        if z_cols:
            stack = _np.column_stack([x_col, y_col] + z_cols)
        else:
            stack = _np.column_stack([x_col, y_col])
        mask = _np.isfinite(stack).all(axis=1)
        stack = stack[mask]
        n_eff = int(stack.shape[0])
        n_z = len(z_cols)
        if n_eff <= n_z + 3:
            self._record_query(source, target, conditioning, 0.0, 1.0, n_eff)
            return 0.0, 1.0, n_eff

        x = stack[:, 0:1]
        y = stack[:, 1:2]
        z = stack[:, 2:] if n_z > 0 else None

        out = self._test.run_test_raw(x, y, z=z)
        statistic, p_value = float(out[0]), float(out[1])
        self._record_query(source, target, conditioning, statistic, p_value, n_eff)
        return statistic, p_value, n_eff


BACKEND_REGISTRY = {
    LinearPartialCorrBackend.name: LinearPartialCorrBackend,
    TigramiteBackend.name: TigramiteBackend,
}


def build_backend(name: str, data: np.ndarray, max_lag: int, **kwargs) -> CIBackend:
    """Instantiate a CI backend by name (config field ``ci.ci_backend``)."""
    if name not in BACKEND_REGISTRY:
        raise KeyError(f"unknown ci_backend '{name}'; available: {sorted(BACKEND_REGISTRY)}")
    return BACKEND_REGISTRY[name](data=data, max_lag=max_lag, **kwargs)


class CIEngine:
    """MCI-style edge-test engine: conditioning set from the target's own lagged history plus
    its accepted lagged parents, with the concrete query delegated to ``backend``.
    """

    def __init__(
        self,
        data: np.ndarray,
        max_lag: int,
        alpha: float = 0.05,
        condition_on_self_history: bool = True,
        backend: Optional[CIBackend] = None,
        ci_backend: str = "linear",
        backend_kwargs: Optional[Dict] = None,
    ) -> None:
        self.data = data
        self.max_lag = max_lag
        self.alpha = alpha
        self.condition_on_self_history = condition_on_self_history
        if backend is None:
            backend = build_backend(ci_backend, data, max_lag, **(backend_kwargs or {}))
        self.backend = backend
        self.n_candidate_edges = 0

    @property
    def n_ci_tests(self) -> int:
        """Total concrete CI queries, counted inside the backend."""
        return self.backend.n_ci_queries

    @property
    def n_ci_queries(self) -> int:
        return self.backend.n_ci_queries

    @property
    def query_log(self) -> List[Dict]:
        return self.backend.query_log

    def _build_conditioning(
        self, edge: Edge, accepted_parents: Optional[Sequence[Edge]]
    ) -> List[Tuple[int, int]]:
        src, tgt, lag = edge
        cond_pairs: List[Tuple[int, int]] = []
        if self.condition_on_self_history:
            for h in range(1, self.max_lag + 1):
                if not (src == tgt and h == lag):
                    cond_pairs.append((tgt, h))
        if accepted_parents:
            for (psrc, ptgt, plag) in accepted_parents:
                if ptgt == tgt and (psrc, plag) != (src, lag):
                    if (psrc, plag) not in cond_pairs:
                        cond_pairs.append((psrc, plag))
        return cond_pairs

    def test_edge(
        self,
        edge: Edge,
        accepted_parents: Optional[Sequence[Edge]] = None,
    ) -> CIResult:
        """Run one MCI-style CI test for ``edge``; counts as one candidate edge."""
        self.n_candidate_edges += 1
        src, tgt, lag = edge
        cond_pairs = self._build_conditioning(edge, accepted_parents)

        queries_before = self.backend.n_ci_queries
        r, p, n_eff = self.backend.ci_query((src, lag), (tgt, 0), cond_pairs)
        n_queries = self.backend.n_ci_queries - queries_before

        if n_eff - len(cond_pairs) - 2 <= 0:
            decision = UNDETERMINED
        elif p < self.alpha:
            decision = ACCEPT
        else:
            decision = REJECT

        return CIResult(
            edge=edge,
            decision=decision,
            statistic=r,
            p_value=p,
            n_effective=n_eff,
            conditioning=tuple(cond_pairs),
            n_queries=n_queries,
            backend=self.backend.name,
        )
