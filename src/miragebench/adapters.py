"""Thin adapters from MirageBench's built-in selectors to typed outputs."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Callable, Dict

from .bench.schema import BenchmarkInstance, LaggedSetOutput
from . import metrics, screen
from .ci import CIEngine


def _record_view(instance: BenchmarkInstance):
    """Expose only the observations and permitted metadata to the numerical routines."""
    return SimpleNamespace(
        data=instance.record,
        distances=instance.metadata.get("distances"),
        meta={"max_lag": instance.max_lag},
    )


def _as_output(result, *, score_key: str, native_level=None) -> LaggedSetOutput:
    return LaggedSetOutput(
        method=result.method,
        track="lagged-set",
        selected=list(result.selected_edges),
        per_edge=list(result.per_edge),
        score_key=score_key,
        native_level=native_level,
        meta={**dict(result.meta), "score_orientation": "larger-is-stronger", "truth_seen": False},
    )


def run_sis(instance: BenchmarkInstance, *, top_n: int | None = None,
            top_frac: float | None = 0.02, threshold: float | None = None,
            seed: int = 0) -> LaggedSetOutput:
    """Run the lagged-correlation SIS baseline and return its set and scores."""
    result = screen.marginal_screen(
        _record_view(instance), instance.candidate_edges, top_n=top_n,
        top_frac=top_frac, threshold=threshold, seed=seed,
    )
    return _as_output(result, score_key="score")


def run_knockoffs(instance: BenchmarkInstance, *, q: float = 0.1,
                  statistic: str = "lasso", seed: int = 0,
                  use_knockpy: str = "fallback") -> LaggedSetOutput:
    """Run the benchmark's time-series knockoff screen. ``use_knockpy='fallback'`` selects the
    shipped Gaussian construction and ``'force'`` requires the optional ``knockpy`` backend,
    raising ImportError when it is missing, so neither setting substitutes for the other."""
    if use_knockpy not in {"fallback", "force"}:
        raise ValueError("use_knockpy must be 'fallback' or 'force'")
    result = screen.knockoff_screen(
        _record_view(instance), instance.candidate_edges, q=q, statistic=statistic,
        use_knockpy="never" if use_knockpy == "fallback" else "force", seed=seed,
    )
    return _as_output(result, score_key="W", native_level=q)


def run_cpss(instance: BenchmarkInstance, *, n_subsamples: int = 50,
             pi_threshold: float = 0.6, q_select: int | None = None,
             seed: int = 0) -> LaggedSetOutput:
    """Run Complementary-Pairs Stability Selection (CPSS)."""
    result = screen.stability_selection(
        _record_view(instance), instance.candidate_edges, n_subsamples=n_subsamples,
        pi_thr=pi_threshold, q_select=q_select, seed=seed,
    )
    return _as_output(result, score_key="selection_freq")


def run_spectral(instance: BenchmarkInstance, *, q: float = 0.1,
                 mode: str = "trim", seed: int = 0) -> LaggedSetOutput:
    """Run the spectral-deconfounding screen followed by pooled BH selection."""
    result = screen.spectral_deconfound_screen(
        _record_view(instance), instance.candidate_edges, q=q,
        spectral_mode=mode, seed=seed,
    )
    return _as_output(result, score_key="score", native_level=q)


def run_pcmci_ci(instance: BenchmarkInstance, *, alpha: float = 0.1,
                 condition_on_self_history: bool = True,
                 ci_backend: str = "linear", backend_kwargs: Dict | None = None,
                 seed: int = 0) -> LaggedSetOutput:
    """Run the ParCorr–BH comparator: one partial-correlation test per candidate lagged edge,
    conditioned on the target's own lags, then pooled Benjamini-Hochberg; not an upstream
    PCMCI+ or PCMCI implementation. An optional Tigramite backend supplies only the primitive
    CI test. ``seed`` is accepted for interface uniformity; this path draws no random numbers."""
    del seed
    engine = CIEngine(
        data=instance.record,
        max_lag=instance.max_lag,
        alpha=alpha,
        condition_on_self_history=condition_on_self_history,
        ci_backend=ci_backend,
        backend_kwargs=backend_kwargs or {},
    )
    candidates = [tuple(edge) for edge in instance.candidate_edges]
    p_values = [float(engine.test_edge(edge, accepted_parents=None).p_value)
                for edge in candidates]
    decisions = metrics.benjamini_hochberg(p_values, alpha=alpha)
    selected = [edge for edge, keep in zip(candidates, decisions) if keep]
    per_edge = [
        {"edge": list(edge), "p_value": p_value, "score": -p_value,
         "selected": bool(keep)}
        for edge, p_value, keep in zip(candidates, p_values, decisions)
    ]
    return LaggedSetOutput(
        method="pcmci_ci",
        track="lagged-set",
        selected=selected,
        per_edge=per_edge,
        score_key="score",
        native_level=alpha,
        meta={
            "alpha": alpha,
            "ci_backend": ci_backend,
            "condition_on_self_history": condition_on_self_history,
            "n_ci_queries": engine.n_ci_queries,
            "score_orientation": "larger-is-stronger",
            "truth_seen": False,
        },
    )


BUILTIN_METHODS: Dict[str, Callable] = {
    "sis": run_sis,
    "knockoffs": run_knockoffs,
    "cpss": run_cpss,
    "spectral": run_spectral,
    "pcmci_ci": run_pcmci_ci,
}


def run_method(name: str, instance: BenchmarkInstance, **kwargs) -> LaggedSetOutput:
    """Run a built-in method by public name; unknown names are rejected explicitly."""
    try:
        method = BUILTIN_METHODS[name]
    except KeyError as exc:
        raise ValueError(f"unknown method {name!r}; choose from {sorted(BUILTIN_METHODS)}") from exc
    return method(instance, **kwargs)


__all__ = [
    "BUILTIN_METHODS",
    "run_method",
    "run_sis",
    "run_knockoffs",
    "run_cpss",
    "run_spectral",
    "run_pcmci_ci",
]
