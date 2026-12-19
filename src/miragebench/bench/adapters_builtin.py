"""Registry adapters for the five core selectors, delegating to :mod:`miragebench.adapters`.

`native_target` records what the method claims, not what the benchmark measures; most of these do
not declare direct-edge FDR under latent confounding, so the lagged-set track is not a native FDR
track.
"""

from __future__ import annotations

from typing import Dict

from ..adapters import run_cpss, run_knockoffs, run_pcmci_ci, run_sis, run_spectral
from .registry import Registration, register
from .schema import BenchmarkInstance, LaggedSetOutput

def _lagged_set_adapter(name: str):
    """Translate a condition dictionary into one public adapter call."""

    def adapter(instance: BenchmarkInstance, config: Dict) -> LaggedSetOutput:
        cond = dict(config["condition"])
        seed = int(config.get("seed", 0))
        fallback_alpha = float(config.get("alpha", 0.1))
        if name == "marginal_screen":
            out = run_sis(
                instance,
                top_n=cond.get("top_n"),
                top_frac=cond.get("top_frac", 0.02),
                threshold=cond.get("threshold"),
                seed=seed,
            )
        elif name == "knockoff_screen":
            unsupported = {
                "n_subsample_blocks": cond.get("n_subsample_blocks", 1),
                "block_frac": cond.get("block_frac", 1.0),
                "prune_k": cond.get("prune_k"),
                "aggregate": cond.get("aggregate", "knockoff_plus"),
            }
            if unsupported != {
                "n_subsample_blocks": 1, "block_frac": 1.0,
                "prune_k": None, "aggregate": "knockoff_plus",
            }:
                raise ValueError(f"unmigrated knockoff options: {unsupported}")
            use_knockpy = cond.get("use_knockpy", "auto")
            if use_knockpy in (False, "never"):
                backend = "fallback"
            elif use_knockpy in (True, "force"):
                backend = "force"
            else:
                raise ValueError(
                    "automatic knockpy fallback is not supported; choose fallback or force")
            out = run_knockoffs(
                instance,
                q=float(cond.get("q", fallback_alpha)),
                statistic=cond.get("statistic", "lasso"),
                seed=seed,
                use_knockpy=backend,
            )
        elif name == "stability_selection":
            if cond.get("prune_k") is not None:
                raise ValueError("topology pruning is not exposed by the public CPSS adapter")
            out = run_cpss(
                instance,
                n_subsamples=int(cond.get("n_subsamples", 50)),
                pi_threshold=float(cond.get("pi_thr", 0.6)),
                q_select=cond.get("q_select"),
                seed=seed,
            )
        elif name == "spectral_deconfound":
            if cond.get("prune_k") is not None:
                raise ValueError("topology pruning is not exposed by the public spectral adapter")
            out = run_spectral(
                instance,
                q=float(cond.get("q", fallback_alpha)),
                mode=cond.get("spectral_mode", "trim"),
                seed=seed,
            )
        elif name == "pcmci_ci":
            if cond.get("prescreen_k") is not None or cond.get("prescreen_top_frac") is not None:
                raise ValueError("PCMCI-CI pre-screening is not exposed by the public adapter")
            ci_cfg = dict(config.get("ci_cfg", {}))
            out = run_pcmci_ci(
                instance,
                alpha=float(cond.get("alpha", fallback_alpha)),
                condition_on_self_history=ci_cfg.get("condition_on_self_history", True),
                ci_backend=ci_cfg.get("ci_backend", "linear"),
                backend_kwargs=ci_cfg.get("backend_kwargs", {}),
                seed=seed,
            )
        else:  # pragma: no cover - guarded by BUILTIN below
            raise ValueError(f"unknown built-in adapter {name!r}")
        out.method = name
        out.meta = {**dict(out.meta), "adapter": "builtin", "wraps": "public adapter"}
        return out

    return adapter


BUILTIN = (
    # name, family, returned object, what the method itself claims
    ("marginal_screen", "statistical", "top-fraction selected set with |lagged correlation| scores",
     "sure screening, not FDR"),
    ("knockoff_screen", "statistical", "selected set with flip-sign W statistics",
     "finite-sample FDR under a known feature law"),
    ("stability_selection", "statistical", "selected set with selection frequencies",
     "PFER bound, a different error criterion"),
    ("spectral_deconfound", "statistical", "selected set with per-edge p-values after BH",
     "per-coefficient inference, not an edge-set FDR guarantee"),
    ("pcmci_ci", "rule-based", "selected set from per-edge CI tests with BH",
     "causal sufficiency; no direct-edge FDR under latent confounding"),
)


def register_builtins() -> None:
    for name, family, obj, native in BUILTIN:
        register(Registration(
            name=name, track="lagged-set", family=family,
            adapter=_lagged_set_adapter(name),
            returned_object=obj, native_target=native, upstream=None,
        ))
