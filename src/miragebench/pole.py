"""Capability-based POLE evaluation for typed method outputs."""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import numpy as np

from .bench import pair
from .bench.schema import Edge, LaggedScoreOutput, LaggedSetOutput, PairSummaryOutput, TypedOutput
from .metrics import selection_metrics


def _validate_lagged_universe(candidates: Sequence[Edge], truth: set[Edge],
                              output: TypedOutput, n_nodes: int) -> None:
    candidate_set = set(candidates)
    if len(candidate_set) != len(candidates):
        raise ValueError("candidate_edges contains duplicates")
    for edge in candidate_set:
        if len(edge) != 3:
            raise ValueError(f"candidate {edge!r} is not a lagged edge")
        j, i, tau = edge
        if not (0 <= int(j) < n_nodes and 0 <= int(i) < n_nodes and int(tau) >= 1):
            raise ValueError(f"candidate edge {edge!r} is outside the declared universe")
    if not truth <= candidate_set:
        raise ValueError(f"true_edges contains {len(truth - candidate_set)} edges outside candidates")
    if isinstance(output, LaggedSetOutput):
        selected = {tuple(edge) for edge in output.selected}
        if not selected <= candidate_set:
            raise ValueError(
                f"selected set contains {len(selected - candidate_set)} edges outside candidates")


def _lagged_scores(output: TypedOutput) -> tuple[Dict[Edge, float] | None, str]:
    if isinstance(output, LaggedScoreOutput):
        return {tuple(e): float(v) for e, v in output.scores.items()}, \
            output.meta.get("score_orientation", "larger-is-stronger")
    if isinstance(output, LaggedSetOutput) and output.score_key:
        scores = {
            tuple(row["edge"]): float(row[output.score_key])
            for row in output.per_edge
            if "edge" in row and output.score_key in row
        }
        return scores or None, output.meta.get("score_orientation", "larger-is-stronger")
    return None, "larger-is-stronger"


def _set_metrics(selected: Iterable[Tuple[int, int]], truth: set[Tuple[int, int]]) -> Dict[str, float]:
    selected, truth = set(selected), set(truth)
    tp, fp = len(selected & truth), len(selected - truth)
    precision = tp / len(selected) if selected else float("nan")
    recall = tp / len(truth) if truth else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if np.isfinite(precision) and np.isfinite(recall) and precision + recall else 0.0)
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": float(tp), "n_selected": float(len(selected))}


def _stable_top_k_pairs(scores: Dict[Tuple[int, int], float],
                        universe: Sequence[Tuple[int, int]], k: int) -> set[Tuple[int, int]]:
    """Reference runner's stable pair-level top-K set for a method with no native set."""
    if k <= 0:
        raise ValueError("shared_budget must be positive")
    missing = set(universe) - set(scores)
    if missing:
        raise ValueError(f"pair scores miss {len(missing)} pairs")
    ranked = sorted(universe, key=lambda candidate: -scores[candidate])
    return set(ranked[:min(k, len(ranked))])


def evaluate_pole(output: TypedOutput, *, true_edges: Iterable[Edge], n_nodes: int,
                  candidate_edges: Sequence[Edge], shared_budget: int | None = None) -> Dict:
    """Evaluate every POLE layer supported by ``output``, unsupported layers ``None``: P ranks
    directed cross-node pairs, O reports a common top-K point and the method's native point, L
    evaluates lag placement among recovered true pairs, E reports descriptive lagged-edge FDP and
    power for a genuine selected set only. No layer issues a formal recovery verdict."""
    truth = {tuple(e) for e in true_edges}
    candidates = [tuple(e) for e in candidate_edges]
    _validate_lagged_universe(candidates, truth, output, n_nodes)
    pair_universe = pair.cross_node_universe(n_nodes)
    pair_truth = pair.project_truth(truth, n_nodes)
    budget = n_nodes if shared_budget is None else int(shared_budget)
    lag_scores, orientation = _lagged_scores(output)

    pair_scores = None
    p_layer = o_shared = None
    if isinstance(output, PairSummaryOutput):
        pair_scores = pair.project_pair_matrix(output.scores, pair_universe)
        p_layer = pair.evaluate_pairs(pair_scores, pair_truth, pair_universe)
        o_shared = {**pair.at_budget(pair_scores, pair_truth, budget)}
    elif lag_scores is not None:
        pair_scores = pair.project_scores(lag_scores, pair_universe, orientation=orientation)
        p_layer = pair.evaluate_pairs(pair_scores, pair_truth, pair_universe)
        o_shared = {**pair.at_budget(pair_scores, pair_truth, budget)}

    if o_shared is not None:
        p, r = o_shared["precision_at_k"], o_shared["recall_at_k"]
        o_shared["f1_at_k"] = 2 * p * r / (p + r) if p + r else 0.0

    native_pairs = None
    if isinstance(output, LaggedSetOutput):
        selected_pairs = {tuple(e)[:2] for e in output.selected if int(tuple(e)[0]) != int(tuple(e)[1])}
        native_pairs = _set_metrics(selected_pairs, pair_truth)

    l_layer = None
    if isinstance(output, LaggedSetOutput):
        evaluated = {tuple(e) for e in output.selected}
        recovered = {(j, i) for j, i, _ in evaluated if (j, i) in pair_truth and j != i}
        if lag_scores is not None:
            reported = pair.lag_maximizers(lag_scores, pair_universe, orientation=orientation)
        else:
            reported = {}
            for j, i, tau in evaluated:
                if j != i:
                    reported.setdefault((j, i), []).append(tau)
        l_layer = pair.lag_accuracy(reported, pair.lag_truth(truth, n_nodes), recovered)
    elif isinstance(output, LaggedScoreOutput):
        # Match the reference runner exactly: rank the projected cross-node pairs, then take the
        # first K in the stable universe order. Selecting K lagged edges first would let several
        # high-scoring lags from one pair consume the pair budget.
        recovered = _stable_top_k_pairs(pair_scores or {}, pair_universe, budget) & pair_truth
        reported = pair.lag_maximizers(lag_scores or {}, pair_universe, orientation=orientation)
        l_layer = pair.lag_accuracy(reported, pair.lag_truth(truth, n_nodes), recovered)

    e_layer = selection_metrics(output.selected, truth) if isinstance(output, LaggedSetOutput) else None
    return {
        "method": output.method,
        "track": output.track,
        "P": p_layer,
        "O": {"shared_budget": o_shared, "native": native_pairs},
        "L": l_layer,
        "E": e_layer,
        "formal_recovery_verdict": None,
    }


__all__ = ["evaluate_pole"]
