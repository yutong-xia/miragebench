"""Projections of heterogeneous method outputs onto directed pairs, and the pair evaluator.

Each projection returns ``{(source j, target i): score}`` over one declared universe; a pair the
method returned nothing for is filled with the worst score in that method's own output.
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Set, Tuple

import numpy as np

Edge = Tuple[int, int, int]        # (source j, target i, lag tau)
Pair = Tuple[int, int]             # (source j, target i)

# -log 0 is undefined; the clip sits far below anything a record of this length resolves.
P_FLOOR = 1e-300

# Score orientation, declared per source rather than inferred from the values.
ORIENTATIONS = ("larger-is-stronger", "p-value")


class PairContractError(ValueError):
    """A projection or evaluation input violated the pair layer's input requirements."""


def cross_node_universe(n_nodes: int) -> Tuple[Pair, ...]:
    """The $N(N-1)$ ordered pairs with distinct endpoints. The headline universe."""
    if n_nodes < 2:
        raise PairContractError(f"cross-node universe needs at least 2 nodes, got {n_nodes}")
    return tuple((j, i) for j in range(n_nodes) for i in range(n_nodes) if j != i)


def self_pair_universe(n_nodes: int) -> Tuple[Pair, ...]:
    """The $N$ self pairs. Reported in their own column, never mixed into the headline."""
    if n_nodes < 1:
        raise PairContractError(f"self-pair universe needs at least 1 node, got {n_nodes}")
    return tuple((i, i) for i in range(n_nodes))


def project_truth(true_edges: Iterable[Edge], n_nodes: int, *,
                  include_self: bool = False) -> Set[Pair]:
    """The pair projection of the true lagged edges; ``include_self`` keeps the self pairs."""
    out: Set[Pair] = set()
    for e in true_edges:
        j, i, tau = (int(x) for x in e)
        if not (0 <= j < n_nodes and 0 <= i < n_nodes):
            raise PairContractError(f"edge {e} is outside the {n_nodes}-node index range")
        if int(tau) < 1:
            raise PairContractError(f"edge {e} has lag {tau}; the truth is lagged, tau >= 1")
        if j == i and not include_self:
            continue
        out.add((j, i))
    return out


def project_scores(scores: Dict[Edge, float], universe: Sequence[Pair], *,
                   orientation: str = "larger-is-stronger") -> Dict[Pair, float]:
    """Collapse per-lag values onto pairs: the max over lag, or -log of the minimum p-value."""
    if orientation not in ORIENTATIONS:
        raise PairContractError(f"unknown orientation {orientation!r}; expected {ORIENTATIONS}")
    best: Dict[Pair, float] = {}
    for e, v in scores.items():
        try:
            j, i, tau = (int(x) for x in e)
        except (TypeError, ValueError):
            raise PairContractError(f"score key {e!r} is not an (j, i, tau) edge")
        if int(tau) < 1:
            raise PairContractError(f"score key {e} has lag {tau}; expected tau >= 1")
        v = float(v)
        if not np.isfinite(v):
            raise PairContractError(f"score for {e} is {v}; non-finite scores are never imputed")
        if orientation == "p-value":
            if not (0.0 <= v <= 1.0):
                raise PairContractError(f"p-value for {e} is {v}, outside [0, 1]")
            v = -np.log(max(v, P_FLOOR))
        cur = best.get((j, i))
        if cur is None or v > cur:
            best[(j, i)] = v
    fill = min(best.values()) if best else 0.0
    return {p: best.get(p, fill) for p in universe}


def project_selected(selected: Iterable[Edge], universe: Sequence[Pair]) -> Dict[Pair, float]:
    """A scoreless selected set as a two-valued indicator: 1.0 if selected at any lag, else 0.0."""
    hit = set()
    for e in selected:
        j, i, tau = (int(x) for x in e)
        if int(tau) < 1:
            raise PairContractError(f"selected edge {e} has lag {tau}; expected tau >= 1")
        hit.add((j, i))
    return {p: (1.0 if p in hit else 0.0) for p in universe}


def project_pair_matrix(mat: np.ndarray, universe: Sequence[Pair]) -> Dict[Pair, float]:
    """A native pair matrix in the ``mat[j, i]`` scores j -> i convention, over the universe."""
    a = np.asarray(mat, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise PairContractError(f"pair matrix must be square, got shape {a.shape}")
    if not np.isfinite(a).all():
        raise PairContractError("pair matrix carries non-finite entries")
    n = a.shape[0]
    for (j, i) in universe:
        if not (0 <= j < n and 0 <= i < n):
            raise PairContractError(f"universe pair {(j, i)} is outside the {n}x{n} matrix")
    return {(j, i): float(a[j, i]) for (j, i) in universe}


def _ordered_groups(values: np.ndarray) -> Iterable[np.ndarray]:
    """Index groups of equal score, strongest first."""
    order = np.argsort(-values, kind="stable")
    v = values[order]
    if v.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(v)) + 1
    return np.split(order, cuts)


def average_precision(scores: Dict[Pair, float], positives: Set[Pair]) -> float:
    """Tie-averaged average precision over the whole universe of ``scores``."""
    pairs = list(scores)
    if not pairs:
        raise PairContractError("cannot score an empty universe")
    y = np.fromiter((1.0 if p in positives else 0.0 for p in pairs), float, len(pairs))
    n_pos = float(y.sum())
    if n_pos == 0:
        return float("nan")
    v = np.fromiter((scores[p] for p in pairs), float, len(pairs))
    if not np.isfinite(v).all():
        raise PairContractError("scores carry non-finite values; refusing to rank")
    total, before, tp_before = 0.0, 0, 0.0
    for grp in _ordered_groups(v):
        g = len(grp)
        p_in = float(y[grp].sum())
        if p_in:
            if g == 1:
                total += (tp_before + 1.0) / (before + 1)
            else:
                for k in range(1, g + 1):
                    exp_tp = tp_before + 1.0 + (p_in - 1.0) * (k - 1) / (g - 1)
                    total += (p_in / g) * exp_tp / (before + k)
        before += g
        tp_before += p_in
    return float(total / n_pos)


def chance_floor(positives: Set[Pair], universe: Sequence[Pair]) -> float:
    """The exact expected AP of a uniformly random ranking of this universe, not the prevalence."""
    u = list(universe)
    if not u:
        raise PairContractError("cannot compute a chance floor over an empty universe")
    g = len(u)
    n_p = sum(1 for q in u if q in positives)
    if n_p == 0:
        return float("nan")
    if g == 1:
        return 1.0
    h_g = float(np.sum(1.0 / np.arange(1, g + 1)))
    return float((h_g + (n_p - 1) / (g - 1) * (g - h_g)) / g)


def prevalence(positives: Set[Pair], universe: Sequence[Pair]) -> float:
    """The classical precision-recall baseline: positives over universe size."""
    u = list(universe)
    if not u:
        raise PairContractError("cannot compute a prevalence over an empty universe")
    return float(sum(1 for q in u if q in positives) / len(u))


def at_budget(scores: Dict[Pair, float], positives: Set[Pair], k: int) -> Dict[str, float]:
    """Precision and recall at a budget of ``k`` pairs, with ties at the cut shared fractionally."""
    if k <= 0:
        raise PairContractError(f"budget must be positive, got {k}")
    pairs = list(scores)
    v = np.fromiter((scores[p] for p in pairs), float, len(pairs))
    y = np.fromiter((1.0 if p in positives else 0.0 for p in pairs), float, len(pairs))
    n_pos = float(y.sum())
    k = min(k, len(pairs))
    taken, tp = 0, 0.0
    for grp in _ordered_groups(v):
        g = len(grp)
        room = k - taken
        if room <= 0:
            break
        m = min(g, room)
        tp += float(y[grp].sum()) * (m / g)
        taken += m
    return {"precision_at_k": tp / k, "recall_at_k": (tp / n_pos) if n_pos else float("nan"),
            "k": float(k), "tp_at_k": tp}


def evaluate_pairs(scores: Dict[Pair, float], positives: Set[Pair],
                   universe: Sequence[Pair], *, budgets: Sequence[int] = ()) -> Dict[str, float]:
    """The pair-layer record for one cell: AUPR, its chance floor, and any budgeted points."""
    u = list(universe)
    if len(set(u)) != len(u):
        raise PairContractError("the universe carries duplicate pairs; a positive would be "
                                "counted more than once")
    if set(scores) != set(u):
        missing, extra = len(set(u) - set(scores)), len(set(scores) - set(u))
        raise PairContractError(
            f"scores do not cover the declared universe exactly: {missing} missing, {extra} extra")
    if not positives <= set(u):
        raise PairContractError("positives fall outside the declared universe")
    out = {"aupr": average_precision(scores, positives),
           "chance": chance_floor(positives, u),
           "prevalence": prevalence(positives, u),
           "n_positive": float(len(positives)), "n_universe": float(len(u))}
    for k in budgets:
        for key, val in at_budget(scores, positives, k).items():
            if key != "k":
                out[f"{key}_{k}"] = val
    return out


def lag_truth(true_edges: Iterable[Edge], n_nodes: int) -> Dict[Pair, Set[int]]:
    """The set of true lags for each true cross-node pair; a pair may be true at several lags."""
    out: Dict[Pair, Set[int]] = {}
    for e in true_edges:
        j, i, tau = (int(x) for x in e)
        if j == i:
            continue
        if not (0 <= j < n_nodes and 0 <= i < n_nodes) or tau < 1:
            raise PairContractError(f"edge {e} is not a valid lagged cross-node edge")
        out.setdefault((j, i), set()).add(tau)
    return out


def lag_maximizers(values: Dict[Edge, float], universe: Iterable[Pair], *,
                   orientation: str = "larger-is-stronger",
                   tol: float = 0.0) -> Dict[Pair, Tuple[int, ...]]:
    """Every maximizing lag per pair, ascending, from the raw per-(source, target, lag) values."""
    if orientation not in ORIENTATIONS:
        raise PairContractError(f"unknown orientation {orientation!r}, expected one of "
                                f"{ORIENTATIONS}")
    if tol < 0:
        raise PairContractError(f"tolerance must be non-negative, got {tol}")
    keep = set(universe)
    best: Dict[Pair, float] = {}
    seen: Dict[Pair, list] = {}
    for e, v in values.items():
        j, i, tau = (int(x) for x in e)
        if (j, i) not in keep:
            continue
        # A p-value is negated so one comparison serves both orientations; the map is monotone.
        key = -float(v) if orientation == "p-value" else float(v)
        seen.setdefault((j, i), []).append((key, tau))
        if (j, i) not in best or key > best[(j, i)]:
            best[(j, i)] = key
    out: Dict[Pair, Tuple[int, ...]] = {}
    for p, items in seen.items():
        top = best[p]
        out[p] = tuple(sorted(tau for key, tau in items if key >= top - tol))
    return out


def lag_accuracy(reported: Dict[Pair, object], truth_lags: Dict[Pair, Set[int]],
                 recovered: Iterable[Pair]) -> Dict[str, float]:
    """Lag accuracy over the recovered true pairs, with credit shared over the maximizing lags.

    ``reported`` may give a single lag or an iterable; the recovery denominator is returned with it.
    """
    rec = [p for p in recovered if p in truth_lags]
    if not rec:
        return {"lag_accuracy": float("nan"), "n_recovered": 0.0, "n_localized": 0.0,
                "n_tied": 0.0}
    credit = 0.0
    tied = 0
    for p in rec:
        got = reported.get(p)
        if got is None:
            continue
        lags = ((int(got),) if isinstance(got, (int, np.integer))
                else tuple(int(t) for t in got))
        if not lags:
            continue
        if len(set(lags)) > 1:
            tied += 1
        credit += len(set(lags) & truth_lags[p]) / len(set(lags))
    return {"lag_accuracy": credit / len(rec), "n_recovered": float(len(rec)),
            "n_localized": credit, "n_tied": float(tied)}
