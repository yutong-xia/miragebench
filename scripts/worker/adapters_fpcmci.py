"""F-PCMCI through upstream's own package: the transfer-entropy filter, then PCMCI.

Separate from worker.py because the method needs a JVM, JPype and IDTxl. Settings: min_lag=1,
max_lag from the cell, TE selection at the package's own default estimator and default alphas, and
tigramite's ParCorr(significance="analytic") as validator. No ground truth is reachable from here.
"""
# Upstream returns M[lag][target, source], transposed here; fpcmci/graph/DAG.py, get_pval_matrix.
# An absent link reads p = 0.0, not 1.0, so the set is read from DAG.get_skeleton() instead.
# run() calls remove_unneeded_features(), so every matrix is indexed over CM.features and is
# remapped back to the record's own column order.
# The filter's surrogate draws escape the cell's seed: selection_methods/TE.py builds IDTxl Data
# with seed=None, and idtxl.data.Data.__init__ then reseeds from OS entropy.
# F-PCMCI is the released `fpcmci` package (GPL-3.0, https://github.com/lcastri/fpcmci) at commit
# 735a4cd60a93a8a92124a468dce0b0c0cffd7ceb, with IDTxl (GPL-3.0,
# https://github.com/pwollstadt/IDTxl) at c7eacfd9ce5ca6cdb371e19a52ea286db0d33f3c supplying the
# transfer-entropy filter and tigramite (GPL-3.0, https://github.com/jakobrunge/tigramite) the
# validator. None is vendored or redistributed here; only this adapter is ours.
from __future__ import annotations

import contextlib
import hashlib
import inspect
import random
from pathlib import Path

import numpy as np

# The dispatch manifest hashes the delegator, so each cell also carries this module's own hash.
ADAPTER_SHA256 = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()

# Projection floor for src/miragebench/bench/pair.py: p = 0.0 is a real return value here.
P_FLOOR = 1e-300

# The benchmark scores lagged edges only, so lag 0 is outside the candidate universe.
FPCMCI_MIN_LAG = 1


TE_SURROGATE_SEED_DERIVATION = (
    "numpy.random.SeedSequence([run_index, construction_index]).generate_state(1)[0], where "
    "construction_index counts IDTxl data-object constructions from 0 within the cell"
)

# Checked at patch time, so a changed IDTxl fails here rather than silently seeding nothing.
_IDTXL_DATA_SIGNATURE = ("self", "data", "dim_order", "normalise", "seed")


def derive_te_data_seed(run_index: int, construction_index: int) -> int:
    """A distinct, reproducible seed for one data-object construction inside one cell."""
    entropy = [int(run_index), int(construction_index)]
    return int(np.random.SeedSequence(entropy).generate_state(1, dtype=np.uint32)[0])


class _ConstructionCounter:
    """How many constructions the patch saw, and which seeds it supplied."""

    def __init__(self) -> None:
        self.count = 0
        self.seeds: list = []


@contextlib.contextmanager
def seeded_te_surrogates(run_index: int):
    """Supply IDTxl's own ``seed`` where the package supplies none; restored on the way out."""
    import idtxl.data as _idtxl_data

    original = _idtxl_data.Data.__init__
    params = tuple(inspect.signature(original).parameters)
    if params != _IDTXL_DATA_SIGNATURE:
        raise RuntimeError(
            "IDTxl's data constructor is not the signature this seeding patch was written "
            f"against: expected {_IDTXL_DATA_SIGNATURE}, found {params}. Refusing to patch, "
            "because a silently mis-supplied seed reads downstream as a reproducible run.")

    counter = _ConstructionCounter()

    def __init__(self, data=None, dim_order="psr", normalise=True, seed=None):
        if seed is None:
            seed = derive_te_data_seed(run_index, counter.count)
            counter.seeds.append(seed)
            counter.count += 1
        return original(self, data=data, dim_order=dim_order, normalise=normalise, seed=seed)

    _idtxl_data.Data.__init__ = __init__
    try:
        yield counter
    finally:
        _idtxl_data.Data.__init__ = original


def run_fpcmci(X: np.ndarray, max_lag: int, seed: int) -> dict:
    """F-PCMCI. The returned graph is its own set; -log of its p-values is the pair score."""
    from fpcmci.CPrinter import CPLevel
    from fpcmci.FPCMCI import FPCMCI
    from fpcmci.preprocessing.data import Data
    from fpcmci.selection_methods.TE import TE, TEestimator
    from fpcmci.version import VERSION as FPCMCI_VERSION
    from tigramite.independence_tests.parcorr import ParCorr

    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise RuntimeError(f"F-PCMCI adapter expects a (T, N) record, got shape {X.shape}")
    n = int(X.shape[1])

    # Covers upstream's global-RNG draws; the filter's surrogates need the patch below.
    np.random.seed(int(seed))
    random.seed(int(seed))

    # Explicit names, so the remap below reads an index out of a mapping we built.
    names = [f"X_{k}" for k in range(n)]
    idx = {name: k for k, name in enumerate(names)}
    data = Data(X.copy(), vars=list(names))

    sig = inspect.signature(FPCMCI.__init__).parameters
    f_alpha_default = float(sig["f_alpha"].default)
    pcmci_alpha_default = float(sig["pcmci_alpha"].default)

    fs = FPCMCI(data,
                min_lag=FPCMCI_MIN_LAG,
                max_lag=int(max_lag),
                sel_method=TE(TEestimator.Gaussian),
                val_condtest=ParCorr(significance="analytic"),
                verbosity=CPLevel.NONE,
                clean_cls=False,
                resfolder=None,
                neglect_only_autodep=False)
    # Inside this block only, every unseeded IDTxl data object gets a seed from the run index.
    with seeded_te_surrogates(int(seed)) as te_seeding:
        _features, CM = fs.run()
    if te_seeding.count == 0:
        raise RuntimeError(
            "F-PCMCI's transfer-entropy filter constructed no IDTxl data object, so the cell's "
            "run index never reached its surrogate draws. Refusing to return a result that "
            "would be recorded as reproducible.")

    # At the record's own width and column order, so a removed variable keeps a worst-value row.
    lag_argmax = np.zeros((n, n), dtype=int)
    selected = np.zeros((n, n), dtype=bool)
    # Unreduced: -log p at every lag with a link, so the maximizing set is recovered downstream.
    lag_scores = np.full((n, n, int(max_lag)), np.nan, dtype=float)
    lagged_selected = np.zeros((n, n, int(max_lag)), dtype=bool)

    best_p: dict = {}                          # (source j, target i) -> smallest p over the lags
    best_lag: dict = {}
    n_links = 0
    surviving: list = []
    if CM is not None and CM.features:
        surviving = list(CM.features)
        unknown = set(surviving) - set(idx)
        if unknown:
            raise RuntimeError(f"F-PCMCI returned unexpected feature names: {sorted(unknown)[:5]}")
        pos_to_col = [idx[name] for name in surviving]

        P = np.asarray(CM.get_pval_matrix(), dtype=float)     # [lag][target, source]
        S = np.asarray(CM.get_skeleton(), dtype=int)          # [lag][target, source], 1 = link
        if P.shape != S.shape:
            raise RuntimeError(f"F-PCMCI p-value {P.shape} and skeleton {S.shape} disagree")
        n_lags, f_rows, f_cols = P.shape
        if f_rows != len(surviving) or f_cols != len(surviving):
            raise RuntimeError("F-PCMCI matrices are not square over its surviving features")

        for l in range(n_lags):
            rows, cols = np.nonzero(S[l])
            for a, b in zip(rows, cols):
                i = pos_to_col[int(a)]
                j = pos_to_col[int(b)]
                p = float(P[l][int(a), int(b)])
                n_links += 1
                selected[j, i] = True                         # orientation: [source, target]
                tau = int(l) + FPCMCI_MIN_LAG
                if 1 <= tau <= int(max_lag):
                    v = float(-np.log(max(p, P_FLOOR)))
                    prev = lag_scores[j, i, tau - 1]
                    lag_scores[j, i, tau - 1] = v if not np.isfinite(prev) else max(prev, v)
                    lagged_selected[j, i, tau - 1] = True
                if (j, i) not in best_p or p < best_p[(j, i)]:
                    best_p[(j, i)] = p
                    best_lag[(j, i)] = int(l) + FPCMCI_MIN_LAG

    # The frozen p-value projection: -log of the smallest p over the lag axis.
    scored = {k: float(-np.log(max(p, P_FLOOR))) for k, p in best_p.items()}
    if scored:
        worst = float(min(scored.values()))
        worst_rule = "smallest -log p present in this cell, the benchmark's fill for a declined pair"
    else:
        worst = 0.0
        worst_rule = "0.0, because the method returned no link on this cell"

    pair_score = np.full((n, n), worst, dtype=float)
    for (j, i), v in scored.items():
        pair_score[j, i] = v
        lag_argmax[j, i] = best_lag[(j, i)]

    if pair_score.shape != (n, n) or lag_argmax.shape != (n, n) or selected.shape != (n, n):
        raise RuntimeError("F-PCMCI adapter produced a matrix of the wrong shape")
    if not np.isfinite(pair_score).all():
        raise RuntimeError("F-PCMCI adapter produced a non-finite pair score")

    dropped = sorted(set(range(n)) - {idx[nm] for nm in surviving})
    return {
        "pair_score": pair_score,
        "lag_argmax": lag_argmax,
        "selected": selected,
        "lag_scores": lag_scores,
        "lagged_selected": lagged_selected,
        "meta": {
            "package": "fpcmci",
            "package_version": str(FPCMCI_VERSION),
            "commit": "735a4cd60a93a8a92124a468dce0b0c0cffd7ceb",
            "adapter_sha256": ADAPTER_SHA256,
            "selection_method": "TE",
            "te_estimator": TEestimator.Gaussian.value,
            "val_condtest": "ParCorr(significance=analytic)",
            "val_condtest_is_adapter_choice": True,
            "min_lag": FPCMCI_MIN_LAG,
            "max_lag": int(max_lag),
            "f_alpha": f_alpha_default,
            "pcmci_alpha": pcmci_alpha_default,
            "alphas_are_package_defaults": True,
            "orientation": "get_pval_matrix is [lag][target, source]; transposed to [cause, effect]",
            "n_original_features": n,
            "n_surviving_features": len(surviving),
            "n_dropped_by_filter": len(dropped),
            "dropped_by_filter": dropped[:40],
            "n_links": int(n_links),
            "worst_value": worst,
            "worst_value_rule": worst_rule,
            # What the patch saw, so a cell whose filter was never entered cannot read as seeded.
            "run_index_seed": int(seed),
            "seed_reaches_te_surrogates": True,
            "n_te_data_constructions": int(te_seeding.count),
            "te_surrogate_seed_derivation": TE_SURROGATE_SEED_DERIVATION,
        },
    }
