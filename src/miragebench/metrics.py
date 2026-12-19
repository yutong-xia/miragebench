"""Discovery metrics: precision/recall, SHD, and FDR-screen summaries.

An estimated edge is correct iff its ``(source, target, lag)`` matches a ground-truth
``candidates.Edge`` exactly; orientation is carried by the source/target order.
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Set, List

from .candidates import Edge


def structural_hamming_distance(
    estimated: Iterable[Edge], truth: Iterable[Edge]
) -> int:
    """SHD over the lagged adjacency: additions + deletions + reversals, a matched
    ``(i, j, lag)`` / ``(j, i, lag)`` pair counting 1 reversal rather than 2."""
    est: Set[Edge] = set(estimated)
    tru: Set[Edge] = set(truth)

    est_only = est - tru
    tru_only = tru - est

    reversals = 0
    counted_est: Set[Edge] = set()
    counted_tru: Set[Edge] = set()
    for (i, j, lag) in est_only:
        rev = (j, i, lag)
        if rev in tru_only and rev not in counted_tru and (i, j, lag) not in counted_est:
            reversals += 1
            counted_est.add((i, j, lag))
            counted_tru.add(rev)

    additions_deletions = (len(est_only) - len(counted_est)) + (len(tru_only) - len(counted_tru))
    return additions_deletions + reversals


# Restates the step-up rule of Benjamini and Hochberg, JRSS-B 1995; no code is copied.
def benjamini_hochberg(p_values: Sequence[float], alpha: float = 0.05) -> List[bool]:
    """Benjamini-Hochberg FDR rule at ``alpha``: one boolean per p-value, in input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    reject = [False] * m
    max_k = -1
    for rank, idx in enumerate(order, start=1):
        if p_values[idx] <= (rank / m) * alpha:
            max_k = rank
    for rank, idx in enumerate(order, start=1):
        if rank <= max_k:
            reject[idx] = True
    return reject


def realized_fdr(selected: Iterable[Edge], truth: Iterable[Edge]) -> float:
    """Realized FDP ``FP / max(1, FP+TP)`` on a selected set, so an empty selection scores 0. One
    run's FDP, not a calibration verdict: that needs the mean over runs against the nominal ``q``."""
    sel: Set[Edge] = set(selected)
    tru: Set[Edge] = set(truth)
    tp = len(sel & tru)
    fp = len(sel - tru)
    return fp / max(1, fp + tp)


def selection_metrics(
    selected: Iterable[Edge], truth: Iterable[Edge]
) -> Dict[str, float]:
    """One-call bundle for a screen's selected set: realized FDR, power, precision, SHD, counts."""
    sel: Set[Edge] = set(selected)
    tru: Set[Edge] = set(truth)
    tp = len(sel & tru)
    fp = len(sel - tru)
    fn = len(tru - sel)
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    return {
        "realized_fdr": fp / max(1, fp + tp),
        "power": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "precision": precision,
        "shd": structural_hamming_distance(sel, tru),
        "tp": tp, "fp": fp, "fn": fn,
        "n_selected": len(sel), "n_truth": len(tru),
    }


def precision_recall_aupr(
    per_edge: Sequence[Dict],
    truth: Iterable[Edge],
    score_key: str,
) -> Dict[str, float]:
    """Average precision of the per-edge ranking by ``score_key``, descending, against the true
    direct edges; returns AUPR plus the prevalence baseline so the lift over chance is explicit."""
    tru: Set[Edge] = set(tuple(e) for e in truth)
    recs = [r for r in per_edge if score_key in r and "edge" in r]
    if not recs:
        return {"aupr": float("nan"), "aupr_baseline": float("nan"), "n_scored": 0}
    scored = sorted(recs, key=lambda r: -float(r[score_key]))
    n_pos = len(tru)
    if n_pos == 0:
        return {"aupr": float("nan"), "aupr_baseline": float("nan"), "n_scored": len(recs)}
    tp = 0
    ap = 0.0
    for i, r in enumerate(scored, start=1):
        if tuple(r["edge"]) in tru:
            tp += 1
            ap += tp / i
    aupr = ap / n_pos
    baseline = n_pos / len(recs)
    return {"aupr": float(aupr), "aupr_baseline": float(baseline), "n_scored": len(recs)}
