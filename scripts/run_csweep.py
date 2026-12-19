"""Sweep the confounding-strength knob and score each selector's lagged-edge set.

For every cell of c x seeds x conditions this runs the condition's selector and writes a run
directory holding metrics.json, trace.json, config.json and the log. Usage:
    python scripts/run_csweep.py --config configs/csweep_validation.yaml
    python scripts/run_csweep.py --config configs/csweep_validation.yaml --c 0.0 0.5 --seeds 0 1"""

from __future__ import annotations

import argparse
import importlib.util
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

CODE_DIR = Path(__file__).resolve().parents[1]

from miragebench.utils import make_run_dir, save_json, set_seed, setup_logging  # noqa: E402
from miragebench.candidates import build_candidate_edges, candidate_space_size  # noqa: E402
from miragebench.ci import CIEngine  # noqa: E402
from miragebench.datasets import load_dataset  # noqa: E402
from miragebench import metrics as M  # noqa: E402
from miragebench import screen as S  # noqa: E402


def _write_selected_edges_csv(path, selected, scm) -> int:
    """Write one row per selected edge: source, target, lag, spatial_distance, is_true.

    ``spatial_distance`` is read from ``scm.distances`` and left empty where that is absent.
    Returns the number of rows written."""
    import csv

    distances = getattr(scm, "distances", None)
    truth = set(scm.true_edges)
    n_nodes = scm.data.shape[1]
    have_dist = (
        distances is not None
        and getattr(distances, "shape", None) == (n_nodes, n_nodes)
    )
    n_rows = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "target", "lag", "spatial_distance", "is_true"])
        for (s, t, lag) in sorted(selected):
            if have_dist:
                dist = f"{float(distances[s, t]):.6f}"
            else:
                dist = ""  # positions/distances unavailable -> empty, not fabricated
            w.writerow([int(s), int(t), int(lag), dist, int((s, t, lag) in truth)])
            n_rows += 1
    return n_rows


def _git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return "unknown"


def _versions() -> dict:
    v = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "sklearn"):
        try:
            v[mod] = getattr(__import__(mod), "__version__", "unknown")
        except Exception:
            v[mod] = "not-installed"
    for mod in ("knockpy", "tigramite"):
        try:
            v[mod] = getattr(__import__(mod), "__version__", "installed")
        except Exception:
            v[mod] = "not-installed"
    return v


def _compact(obj) -> str:
    """JSON with no whitespace: the header is parsed as space-separated ``key=value`` pairs."""
    import json
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, default=str)


def _init_log_summary(path: Path, *, cfg, scm_cfg, ci_cfg, c_grid, seeds, conditions,
                      git_commit, versions, tag_suffix) -> None:
    """Create or append a header block to the summary log.

    The header records the regime the result lines below it were produced under, and is appended,
    so a re-run adds a new header and new lines rather than overwriting the old ones."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cond_names = [c.get("name", c.get("kind")) for c in conditions]
    # Surface the per-condition q / pi_thr so the calibration regime is self-describing.
    q_vals = sorted({c.get("q") for c in conditions if c.get("q") is not None})
    cond_tuning = {
        c.get("name", c.get("kind")): {k: c[k] for k in
                                       ("q", "spectral_mode", "pi_thr", "q_select", "top_frac",
                                        "top_n", "threshold", "statistic", "aggregate", "prune_k",
                                        "n_subsamples", "n_subsample_blocks", "block_frac",
                                        "alpha", "pc_alpha", "prescreen_k", "mark_policy")
                                       if k in c and c[k] is not None}
        for c in conditions
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(
            f"# ==== run_csweep summary @ {datetime.now().isoformat()} ====\n"
            f"# experiment={cfg.get('experiment', {}).get('name', '?')} "
            f"dataset={cfg.get('data', {}).get('dataset', 'semi_synthetic')} "
            f"tag_suffix={tag_suffix}\n"
            f"# n_nodes={scm_cfg.get('n_nodes')} max_lag={scm_cfg.get('max_lag')} "
            f"n_timesteps={scm_cfg.get('n_timesteps')} "
            f"n_latent={scm_cfg.get('n_latent')} group_size={scm_cfg.get('group_size')} "
            f"effective_group_size={max(1, min(int(scm_cfg.get('group_size', 10**9)), int(scm_cfg.get('n_nodes'))))} "
            f"alignment={scm_cfg.get('alignment')} dgp={scm_cfg.get('dgp')}\n"
            f"# ci_backend={ci_cfg.get('ci_backend')} alpha={ci_cfg.get('alpha')} "
            f"q_vals={q_vals or 'default(0.1)'}\n"
            f"# c_grid={list(c_grid)} seeds={list(seeds)} conditions={cond_names}\n"
            # The operating point each selector ran at, which no other header field carries.
            f"# condition_tuning={_compact(cond_tuning)}\n"
            f"# git={git_commit} versions={versions}\n"
        )


def _append_log_summary(path: Path, *, cond_name, c_val, seed, sel_m, aupr, extra=None) -> None:
    """Append one result line to the summary log, in the fixed parseable format
    ``condition=<cond> c=<c> seed=<s> -> realized_fdr=<f> power=<p> aupr=<a> n_sel=<n>``, with any
    trailing ``extra`` after those fields."""
    line = (f"condition={cond_name} c={c_val} seed={seed} -> "
            f"realized_fdr={sel_m['realized_fdr']:.3f} power={sel_m['power']:.3f} "
            f"aupr={aupr:.3f} n_sel={sel_m['n_selected']:d}")
    if extra:
        line += " " + extra
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _pcmci_ci_select(scm, candidate_edges, ci_cfg, alpha,
                     *, prescreen_k=None, prescreen_top_frac=None):
    """CI-test discovery comparator: test every candidate edge once, keep BH-FDR rejections.

    Returns ``(selected_edges, per_edge, n_ci_queries, prescreen_audit)``. A configured truth-free
    marginal pre-screen restricts the tested set, its pruned edges kept at p=1.0 as non-selections."""
    from miragebench.prefilter import prescreen_candidate_edges

    max_lag = int(scm.meta["max_lag"])
    all_edges = list(candidate_edges)

    prescreen_audit = {"prescreen": "none"}
    forbidden: set = set()
    if prescreen_k is not None or prescreen_top_frac is not None:
        survivors, prescreen_audit = prescreen_candidate_edges(
            scm, all_edges, top_k=prescreen_k, top_frac=prescreen_top_frac,
        )
        survivor_set = set(survivors)
        forbidden = set(e for e in all_edges if e not in survivor_set)
        test_edges = survivors
    else:
        test_edges = all_edges

    engine = CIEngine(
        data=scm.data, max_lag=max_lag, alpha=alpha,
        condition_on_self_history=ci_cfg.get("condition_on_self_history", True),
        ci_backend=ci_cfg.get("ci_backend", "linear"),
        backend_kwargs=ci_cfg.get("backend_kwargs", {}),
    )
    pvals = []
    for e in test_edges:
        res = engine.test_edge(e, accepted_parents=None)
        pvals.append(res.p_value)
    # BH runs over the survivor p-values only, the reduced multiple-testing object.
    decisions = M.benjamini_hochberg(pvals, alpha=alpha)
    selected = [test_edges[i] for i, d in enumerate(decisions) if d]
    per_edge = [{"edge": list(test_edges[i]), "p_value": float(pvals[i]),
                 "score": -float(pvals[i]), "selected": bool(decisions[i])}
                for i in range(len(test_edges))]
    # Keep every candidate represented (p=1, forced non-selection) so AUPR / counts are intact.
    for e in all_edges:
        if e in forbidden:
            per_edge.append({"edge": list(e), "p_value": 1.0, "score": -1.0,
                             "selected": False})
    return selected, per_edge, engine.n_ci_queries, prescreen_audit


def _pcmci_plain_select(scm, candidate_edges, alpha, *, pc_alpha=0.05):
    """PCMCI (Runge et al. 2019) via tigramite's run_pcmci, then the shared BH step at ``alpha``.

    tigramite returns ``p_matrix[j, i, tau]`` for ``x_j(t-tau) -> x_i(t)``, a convention verified
    against planted edges rather than assumed."""
    from tigramite.pcmci import PCMCI
    from tigramite.independence_tests.parcorr import ParCorr
    import tigramite.data_processing as pp

    max_lag = int(scm.meta["max_lag"])
    all_edges = list(candidate_edges)
    pcmci = PCMCI(dataframe=pp.DataFrame(np.asarray(scm.data)),
                  cond_ind_test=ParCorr(), verbosity=0)
    res = pcmci.run_pcmci(tau_max=max_lag, tau_min=1, pc_alpha=pc_alpha)
    P = res["p_matrix"]
    exp = (scm.data.shape[1], scm.data.shape[1], max_lag + 1)
    if P.shape != exp:
        raise RuntimeError(f"pcmci p_matrix shape {P.shape} != {exp}; the mapping would be wrong")

    pvals = [float(P[j, i, tau]) for (j, i, tau) in all_edges]
    decisions = M.benjamini_hochberg(pvals, alpha=alpha)
    selected = [all_edges[k] for k, d in enumerate(decisions) if d]
    per_edge = [{"edge": list(all_edges[k]), "p_value": pvals[k],
                 "score": -pvals[k], "selected": bool(decisions[k])}
                for k in range(len(all_edges))]
    return selected, per_edge, len(all_edges), {"method": "pcmci", "pc_alpha": pc_alpha}


def _mvgc_select(scm, candidate_edges, alpha):
    """Multivariate Granger causality: a VAR at the true lag, one Wald test per edge, then BH.

    statsmodels returns ``coefs[lag-1][i, j]`` for ``x_j(t-lag) -> x_i(t)``, the transpose of
    tigramite's convention above; both are verified against planted edges."""
    from statsmodels.tsa.api import VAR
    from scipy import stats as _stats

    max_lag = int(scm.meta["max_lag"])
    all_edges = list(candidate_edges)
    fit = VAR(np.asarray(scm.data)).fit(max_lag, trend="n")
    coefs = fit.coefs                      # (lag, i, j)
    n = scm.data.shape[1]
    if coefs.shape != (max_lag, n, n):
        raise RuntimeError(f"VAR coefs shape {coefs.shape}; the mapping would be wrong")
    # stderr is (n_params_per_eq, n_eq) with rows ordered lag-major over the lagged regressors.
    se = np.asarray(fit.stderr)
    pvals = []
    for (j, i, tau) in all_edges:
        row = (tau - 1) * n + j            # regressor x_j(t-tau) in equation i
        b = float(coefs[tau - 1][i, j])
        s = float(se[row, i])
        z = b / s if s > 0 else 0.0
        pvals.append(float(2.0 * _stats.norm.sf(abs(z))))
    decisions = M.benjamini_hochberg(pvals, alpha=alpha)
    selected = [all_edges[k] for k, d in enumerate(decisions) if d]
    per_edge = [{"edge": list(all_edges[k]), "p_value": pvals[k],
                 "score": -pvals[k], "selected": bool(decisions[k])}
                for k in range(len(all_edges))]
    return selected, per_edge, len(all_edges), {"method": "mvgc", "trend": "n"}


def _pwgc_select(scm, candidate_edges, alpha):
    """Pairwise Granger causality: one bivariate VAR per candidate pair, one Wald test per edge.

    It differs from the mvgc member in the conditioning set alone. In a bivariate fit ordered
    (source, target) the target is index 1 and the source index 0, and the shared BH step follows."""
    from statsmodels.tsa.api import VAR
    from scipy import stats as _stats

    max_lag = int(scm.meta["max_lag"])
    all_edges = list(candidate_edges)
    data = np.asarray(scm.data)
    cache = {}
    pvals = []
    for (j, i, tau) in all_edges:
        key = (j, i)
        if key not in cache:
            if j == i:
                # A self-edge: stacking the series against itself is singular, so the pairwise
                # model is an explicit AR least squares rather than a dropped candidate.
                y = data[max_lag:, j]
                Xd = np.column_stack([data[max_lag - L:len(data) - L, j]
                                      for L in range(1, max_lag + 1)])
                XtX_inv = np.linalg.pinv(Xd.T @ Xd)
                beta = XtX_inv @ (Xd.T @ y)
                resid = y - Xd @ beta
                s2 = float(resid @ resid) / max(len(y) - Xd.shape[1], 1)
                sd_beta = np.sqrt(np.maximum(np.diag(XtX_inv) * s2, 0.0))
                cache[key] = ("ar", beta, sd_beta)
            else:
                fit = VAR(data[:, [j, i]]).fit(max_lag, trend="n")
                cache[key] = ("var", np.asarray(fit.coefs), np.asarray(fit.stderr))
        kindc, A, B = cache[key]
        if kindc == "ar":
            b, sd = float(A[tau - 1]), float(B[tau - 1])
        else:
            b = float(A[tau - 1][1, 0])       # effect of source (col 0) on target (col 1)
            sd = float(B[(tau - 1) * 2 + 0, 1])
        z = b / sd if sd > 0 else 0.0
        pvals.append(float(2.0 * _stats.norm.sf(abs(z))))
    decisions = M.benjamini_hochberg(pvals, alpha=alpha)
    selected = [all_edges[k] for k, d in enumerate(decisions) if d]
    per_edge = [{"edge": list(all_edges[k]), "p_value": pvals[k],
                 "score": -pvals[k], "selected": bool(decisions[k])}
                for k in range(len(all_edges))]
    return selected, per_edge, len(all_edges), {"method": "pwgc", "conditioning": "pairwise"}


# Optional Python packages each condition kind's lazy import needs; pcmci_ci needs tigramite only
# when its ci_backend is set to tigramite (the linear backend is core).
CONDITION_PACKAGE_REQUIREMENTS = {
    "pcmci_plain": ("tigramite",),
    "mvgc": ("statsmodels",),
    "pwgc": ("statsmodels",),
}


def preflight_conditions(conditions, *, ci_backend: str) -> None:
    """Refuse a missing optional package before any record is generated, in the same named form
    scripts/worker/worker.py gives for a missing worker package: naming what is absent rather
    than letting the first lazy import raise a raw ModuleNotFoundError mid-run."""
    checked = {}
    for cond in conditions:
        kind = cond.get("kind", cond.get("name"))
        pkgs = CONDITION_PACKAGE_REQUIREMENTS.get(kind, ())
        if kind == "pcmci_ci" and ci_backend == "tigramite":
            pkgs = ("tigramite",)
        if pkgs:
            checked[kind] = pkgs
    for kind, pkgs in checked.items():
        missing = [p for p in pkgs if importlib.util.find_spec(p) is None]
        if missing:
            raise SystemExit(
                f"{kind} is a shipped MirageBench condition, but its optional Python environment "
                f"is incomplete: missing Python package(s) {', '.join(missing)}. No substitute "
                f"condition was run.")


def run_condition(cond, *, scm, candidate_edges, ci_cfg, alpha, seed):
    """Run one selector condition; return (selected_edges, per_edge, score_key, extra_meta)."""
    kind = cond.get("kind", cond.get("name"))
    if kind == "marginal_screen":
        r = S.marginal_screen(scm, candidate_edges, top_frac=cond.get("top_frac", 0.02),
                              top_n=cond.get("top_n"), threshold=cond.get("threshold"), seed=seed)
        return r.selected_edges, r.per_edge, "score", r.meta
    if kind == "knockoff_screen":
        r = S.knockoff_screen(
            scm, candidate_edges, q=cond.get("q", alpha if alpha else 0.1),
            statistic=cond.get("statistic", "lasso"),
            n_subsample_blocks=cond.get("n_subsample_blocks", 1),
            block_frac=cond.get("block_frac", 1.0),
            prune_k=cond.get("prune_k"), aggregate=cond.get("aggregate", "knockoff_plus"),
            use_knockpy=cond.get("use_knockpy", "auto"), seed=seed,
        )
        return r.selected_edges, r.per_edge, "W", r.meta
    if kind == "stability_selection":
        r = S.stability_selection(
            scm, candidate_edges, n_subsamples=cond.get("n_subsamples", 50),
            pi_thr=cond.get("pi_thr", 0.6), q_select=cond.get("q_select"),
            prune_k=cond.get("prune_k"), seed=seed,
        )
        return r.selected_edges, r.per_edge, "selection_freq", r.meta
    if kind == "spectral_deconfound":
        r = S.spectral_deconfound_screen(
            scm, candidate_edges, q=cond.get("q", alpha if alpha else 0.1),
            spectral_mode=cond.get("spectral_mode", "trim"),
            prune_k=cond.get("prune_k"), seed=seed,
        )
        return r.selected_edges, r.per_edge, "score", r.meta
    if kind in ("pcmci_plain", "mvgc", "pwgc"):
        _q = cond.get("q", alpha if alpha else 0.1)
        fn = {"pcmci_plain": _pcmci_plain_select, "mvgc": _mvgc_select,
              "pwgc": _pwgc_select}[kind]
        sel, per_edge, n_tested, audit = fn(scm, candidate_edges, _q)
        return sel, per_edge, "score", {"n_tested": n_tested, "q": _q, **audit}
    if kind == "pcmci_ci":
        sel, per_edge, n_q, prescreen_audit = _pcmci_ci_select(
            scm, candidate_edges, ci_cfg, cond.get("alpha", alpha),
            prescreen_k=cond.get("prescreen_k"),
            prescreen_top_frac=cond.get("prescreen_top_frac"),
        )
        return sel, per_edge, "score", {"n_ci_queries": n_q, "alpha": cond.get("alpha", alpha),
                                        "prescreen": prescreen_audit}
    raise ValueError(f"unknown condition kind '{kind}'")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--c", type=float, nargs="*", default=None, help="override the c grid")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="override the seed list")
    ap.add_argument("--conditions", type=str, nargs="*", default=None,
                    help="run only these condition names")
    ap.add_argument("--n-nodes", type=int, default=None, help="override scm.n_nodes")
    ap.add_argument("--n-latent", type=int, default=None,
                    help="override scm.n_latent, the latent-driver count H")
    ap.add_argument("--spectral-mode", default=None,
                    help="override the spectral transform of the deconfounding screens: "
                         "trim | none | project.")
    ap.add_argument("--max-lag", type=int, default=None,
                    help="override scm.max_lag. L multiplies the candidate set size N^2 L "
                         "without changing the confounding geometry.")
    ap.add_argument("--group-size", type=int, default=None,
                    help="override scm.group_size, the requested per-latent loading width. The "
                         "generator applies min(group_size, n_nodes) and records it as "
                         "effective_group_size; pass --require-pervasive to assert full loading.")
    ap.add_argument("--n-timesteps", type=int, default=None, help="override scm.n_timesteps")
    ap.add_argument("--t-steps", type=int, default=None,
                    help="alias for --n-timesteps (T-scaling); --n-timesteps takes precedence")
    ap.add_argument("--ci-backend", choices=["linear", "tigramite"], default=None)
    ap.add_argument("--tag-suffix", default=None)
    ap.add_argument("--require-pervasive", action="store_true",
                    help="abort unless every latent driver loads every node; guards against "
                         "silently inheriting a group_size cap")
    # One parseable line per cell, appended to a persistent file, so a number traces to a log.
    ap.add_argument("--log-summary", type=Path, default=None,
                    help="append a parseable 'condition=.. c=.. seed=.. -> realized_fdr=.. power=.. "
                         "aupr=.. n_sel=..' line per cell to this persistent summary file.")
    ap.add_argument("--pcmci-prescreen-top-frac", type=float, default=None,
                    help="override the marginal top-fraction pre-screen for pcmci_ci cells "
                         "(restrict the candidate set to the top fraction by |lagged corr| BEFORE the "
                         "CI tests + BH, so a fair ParCorr–BH comparator is not flooded by the "
                         "full O(N^2 L) set). "
                         "None keeps the config value; applied only to pcmci_ci conditions.")
    ap.add_argument("--pcmci-prescreen-k", type=int, default=None,
                    help="override the marginal top-K pre-screen size (survivor count) for "
                         "pcmci_ci cells. Takes precedence over --pcmci-prescreen-top-frac. None keeps "
                         "the config value; applied only to pcmci_ci conditions.")
    # Ablation overrides, each applied only to the condition kinds where it is meaningful.
    ap.add_argument("--q", type=float, default=None,
                    help="override nominal FDR q for knockoff_screen and spectral_deconfound cells")
    ap.add_argument("--pi-thr", type=float, default=None,
                    help="override CPSS selection threshold pi_thr for stability_selection cells")
    ap.add_argument("--prune-k", type=int, default=None,
                    help="override prune_k, the topology-prune radius, for screen cells")
    ap.add_argument("--n-subsample-blocks", type=int, default=None,
                    help="override knockoff TSKI block count")
    ap.add_argument("--block-frac", type=float, default=None,
                    help="override knockoff TSKI block fraction")
    ap.add_argument("--statistic", default=None,
                    help="override knockoff importance statistic (lasso|marginal)")
    ap.add_argument("--dgp", choices=["linear", "nonlinear"], default=None,
                    help="override scm.dgp")
    ap.add_argument("--ci-test", default=None,
                    help="override ci.backend_kwargs.ci_test, e.g. parcorr|gpdc, used by pcmci_ci")
    ap.add_argument("--log-selected-edges", action="store_true",
                    help="write a selected_edges.csv per run, one row per selected edge "
                         "(source,target,lag,spatial_distance,is_true). Off by default.")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    scm_cfg = dict(cfg.get("scm", {}))
    if args.n_nodes is not None:
        scm_cfg["n_nodes"] = args.n_nodes
    if args.n_latent is not None:
        scm_cfg["n_latent"] = args.n_latent
    if args.group_size is not None:
        scm_cfg["group_size"] = args.group_size
    if args.max_lag is not None:
        scm_cfg["max_lag"] = args.max_lag
    # --n-timesteps wins; --t-steps is the T-scaling alias, so a driver can pass either name.
    n_timesteps_override = args.n_timesteps if args.n_timesteps is not None else args.t_steps
    if n_timesteps_override is not None:
        scm_cfg["n_timesteps"] = n_timesteps_override
    if args.dgp is not None:
        scm_cfg["dgp"] = args.dgp
    ci_cfg = dict(cfg.get("ci", {}))
    if args.ci_backend is not None:
        ci_cfg["ci_backend"] = args.ci_backend
    if args.ci_test is not None:
        ci_cfg["backend_kwargs"] = {**dict(ci_cfg.get("backend_kwargs", {})), "ci_test": args.ci_test}
    alpha = ci_cfg.get("alpha", 0.1)


    c_grid = args.c if args.c is not None else cfg.get("c_grid", [0.0, 0.25, 0.5, 1.0, 1.5, 2.0])
    seeds = args.seeds if args.seeds is not None else cfg.get("seeds", [0, 1, 2])
    conditions = cfg.get("conditions", [])
    if args.conditions:
        conditions = [c for c in conditions if c.get("name", c.get("kind")) in args.conditions]
        if not conditions:
            raise SystemExit(f"no conditions matched {args.conditions}")

    # Applied per kind, so the saved config.json records the value actually used.
    for cond in conditions:
        kind = cond.get("kind", cond.get("name"))
        if args.q is not None and kind in ("knockoff_screen", "spectral_deconfound"):
            cond["q"] = args.q
        if args.spectral_mode is not None and kind == "spectral_deconfound":
            cond["spectral_mode"] = args.spectral_mode
        if args.pi_thr is not None and kind == "stability_selection":
            cond["pi_thr"] = args.pi_thr
        if args.prune_k is not None and kind in (
            "knockoff_screen", "stability_selection", "spectral_deconfound"):
            cond["prune_k"] = args.prune_k
        if args.n_subsample_blocks is not None and kind == "knockoff_screen":
            cond["n_subsample_blocks"] = args.n_subsample_blocks
        if args.block_frac is not None and kind == "knockoff_screen":
            cond["block_frac"] = args.block_frac
        if args.statistic is not None and kind == "knockoff_screen":
            cond["statistic"] = args.statistic
        if args.pcmci_prescreen_k is not None and kind == "pcmci_ci":
            cond["prescreen_k"] = args.pcmci_prescreen_k
        if args.pcmci_prescreen_top_frac is not None and kind == "pcmci_ci":
            cond["prescreen_top_frac"] = args.pcmci_prescreen_top_frac

    # Refuse a missing optional package for every condition in this run before generating the
    # first instance, rather than failing mid-grid on whichever cell first imports it.
    preflight_conditions(conditions, ci_backend=ci_cfg.get("ci_backend", "linear"))

    dataset_name = cfg.get("data", {}).get("dataset", "semi_synthetic")
    contemporaneous = cfg.get("candidates", {}).get("contemporaneous", False)
    exp_root = CODE_DIR / "experiments"
    git_commit = _git_commit()
    versions = _versions()

    # The regime header goes in before any cell, so every line below it is attributable.
    if args.log_summary is not None:
        _init_log_summary(
            args.log_summary, cfg=cfg, scm_cfg=scm_cfg, ci_cfg=ci_cfg, c_grid=c_grid,
            seeds=seeds, conditions=conditions, git_commit=git_commit, versions=versions,
            tag_suffix=args.tag_suffix,
        )

    for c_val in c_grid:
        for cond in conditions:
            cond_name = cond.get("name", cond.get("kind"))
            for seed in seeds:
                set_seed(seed)
                suffix = f"_{args.tag_suffix}" if args.tag_suffix else ""
                ctag = f"c{c_val}".replace(".", "p")
                tag = f"csweep_{dataset_name}_{cond_name}_{ctag}{suffix}"
                run_dir = make_run_dir(tag=tag, seed=seed, root=exp_root)
                logger = setup_logging(run_dir)
                start = datetime.now()
                logger.info("c-sweep run: condition=%s c=%s seed=%d git=%s",
                            cond_name, c_val, seed, git_commit)

                # A fresh SCM per (c, seed). The seed fixes the graph, so only the latent term
                # scales with c and a change across c isolates the effect of c.
                this_scm_cfg = dict(scm_cfg)
                this_scm_cfg["confounding_strength"] = float(c_val)
                scm = load_dataset(dataset_name, seed=seed, **this_scm_cfg)
                # group_size is a requested cap; what was actually loaded is recorded per run.
                g_eff = scm.meta.get("effective_group_size")
                if g_eff is not None and float(c_val) > 0:
                    logger.info("pervasiveness: requested group_size=%s -> loaded %d of %d nodes "
                                "per driver (%s)", this_scm_cfg.get("group_size"), g_eff,
                                scm.data.shape[1],
                                "FULLY PERVASIVE" if g_eff == scm.data.shape[1] else "PARTIAL")
                    if args.require_pervasive and g_eff != scm.data.shape[1]:
                        raise SystemExit(
                            f"--require-pervasive: driver loads {g_eff} of {scm.data.shape[1]} "
                            f"nodes (group_size={this_scm_cfg.get('group_size')}). Refusing to "
                            "write a partially pervasive cell.")
                n_nodes = scm.data.shape[1]
                max_lag = int(scm.meta["max_lag"])
                candidate_edges = build_candidate_edges(n_nodes, max_lag, contemporaneous=contemporaneous)
                space = candidate_space_size(n_nodes, max_lag, contemporaneous)
                truth = sorted(scm.true_edges)

                selected, per_edge, score_key, extra = run_condition(
                    cond, scm=scm, candidate_edges=candidate_edges, ci_cfg=ci_cfg,
                    alpha=alpha, seed=seed,
                )
                end = datetime.now()

                sel_m = M.selection_metrics(selected, truth)
                aupr = M.precision_recall_aupr(per_edge, truth, score_key)

                metrics = {
                    "milestone": "csweep",
                    "condition": cond_name, "kind": cond.get("kind", cond_name),
                    "confounding_strength": float(c_val), "seed": seed,
                    "dataset": dataset_name, "git_commit": git_commit,
                    "n_true_edges": len(truth), "candidate_space_size": space,
                    "n_confounded_pairs": scm.meta.get("n_confounded_pairs"),
                    **sel_m,
                    "aupr": aupr["aupr"], "aupr_baseline": aupr["aupr_baseline"],
                    "score_key": score_key, "condition_meta": extra,
                    "duration_seconds": (end - start).total_seconds(),
                }
                save_json(metrics, run_dir / "metrics.json")
                save_json({"per_edge": per_edge, "true_edges": [list(e) for e in truth]},
                          run_dir / "trace.json")
                save_json({"config": cfg, "scm_cfg": this_scm_cfg, "ci_cfg": ci_cfg,
                           "condition": cond, "scm_meta": scm.meta, "seed": seed,
                           "git_commit": git_commit, "versions": versions,
                           "start_time": start.isoformat(), "end_time": end.isoformat()},
                          run_dir / "config.json")
                if args.log_selected_edges:
                    n_rows = _write_selected_edges_csv(
                        run_dir / "selected_edges.csv", selected, scm)
                    logger.info("diagnostic: wrote selected_edges.csv (%d selected edges)", n_rows)
                logger.info(
                    "condition=%s c=%s seed=%d -> realized_fdr=%.3f power=%.3f aupr=%.3f n_sel=%d",
                    cond_name, c_val, seed, sel_m["realized_fdr"], sel_m["power"],
                    aupr["aupr"], sel_m["n_selected"],
                )

                if args.log_summary is not None:
                    _append_log_summary(
                        args.log_summary, cond_name=cond_name, c_val=c_val, seed=seed,
                        sel_m=sel_m, aupr=aupr["aupr"],
                    )


if __name__ == "__main__":
    main()
