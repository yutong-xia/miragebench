"""One evaluator per track. Truth enters here and nowhere else; a wrong-track output is refused."""

from __future__ import annotations

from . import pair as _pair

from typing import Dict, Iterable, Sequence, Set


from .schema import (BLOCKED_TRACKS, Edge, LaggedScoreOutput, LaggedSetOutput, PairSummaryOutput,
                     TypedOutput)


class WrongTrack(TypeError):
    """An output was handed to an evaluator that does not score its object."""


def _require(out: TypedOutput, cls, track: str):
    if not isinstance(out, cls) or out.track != track:
        raise WrongTrack(
            f"{out.method!r} returned a {type(out).__name__} on the {out.track!r} track; the "
            f"{track!r} evaluator scores a different object and will not coerce it.")


def evaluate_lagged_set(out: LaggedSetOutput, true_edges: Iterable[Edge],
                        candidate_edges: Sequence[Edge]) -> Dict:
    """FDP and power over the lagged universe. The only track that feeds the recovery map."""
    _require(out, LaggedSetOutput, "lagged-set")
    truth: Set[Edge] = {tuple(e) for e in true_edges}
    sel: Set[Edge] = {tuple(e) for e in out.selected}
    fp, tp = len(sel - truth), len(sel & truth)
    return {
        "track": "lagged-set",
        "fdp": fp / max(len(sel), 1),
        "power": tp / len(truth) if truth else float("nan"),
        "n_selected": len(sel),
        "n_candidates": len(candidate_edges),
        "recovery_eligible": True,
    }


def evaluate_lagged_score(out: LaggedScoreOutput, true_edges: Iterable[Edge],
                          candidate_edges: Sequence[Edge]) -> Dict:
    """AUPR and the cell's own chance floor. No selected set, so no FDP and no verdict."""
    _require(out, LaggedScoreOutput, "lagged-score")
    truth: Set[Edge] = {tuple(e) for e in true_edges}
    cands = [tuple(e) for e in candidate_edges]
    missing = [e for e in cands if e not in out.scores]
    if missing:
        raise ValueError(
            f"{out.method!r} scored {len(cands) - len(missing)} of {len(cands)} candidates; a "
            "lagged-score output must cover the whole universe or its AUPR is not comparable.")
    recs = [{"edge": list(e), "score": float(out.scores[e])} for e in cands]
    return {
        "track": "lagged-score",
        "aupr_tie_averaged": tie_averaged_average_precision(recs, truth),
        "chance_floor": _pair.chance_floor(set(truth), list(cands)) if cands else float("nan"),
        "prevalence": len(truth) / len(cands) if cands else float("nan"),
        "n_scored": len(cands),
        "recovery_eligible": False,
        "calibratability": None,   # requires a separately frozen calibration protocol
    }


def tie_averaged_average_precision(records: Sequence[Dict], truth: Set) -> float:
    """Tie-averaged AP, delegated to ``bench.pair``, normalized over the positives actually scored."""
    if not records or not truth:
        return float("nan")
    scores = {tuple(r["edge"]): float(r["score"]) for r in records}
    positives = {tuple(e) for e in truth}
    return _pair.average_precision(scores, positives & set(scores))


def evaluate_pair_summary(out: PairSummaryOutput, true_edges: Iterable[Edge]) -> Dict:
    """Scored on the collapsed truth, never against a lagged-edge FDP."""
    _require(out, PairSummaryOutput, "pair-summary")
    n = out.scores.shape[0]
    pair_truth = {(int(j), int(i)) for (j, i, _t) in true_edges}
    recs = [{"edge": [j, i], "score": float(out.scores[j, i])} for j in range(n) for i in range(n)]
    return {
        "track": "pair-summary",
        "pair_aupr_tie_averaged": tie_averaged_average_precision(recs, pair_truth),
        "pair_chance_floor": _pair.chance_floor(set(pair_truth), [(i, j) for i in range(n) for j in range(n)]) if n else float("nan"),
        "pair_prevalence": len(pair_truth) / (n * n) if n else float("nan"),
        "n_pair_positives": len(pair_truth),
        "pair_universe": n * n,
        "recovery_eligible": False,
    }
EVALUATORS = {
    "lagged-set": evaluate_lagged_set,
    "lagged-score": evaluate_lagged_score,
    "pair-summary": evaluate_pair_summary,
}


def evaluate(out: TypedOutput, **kwargs) -> Dict:
    if out.track in BLOCKED_TRACKS:
        raise WrongTrack(
            f"the {out.track!r} track is blocked: its truth projection has not been derived for "
            "this generator, so nothing may be scored in it.")
    return EVALUATORS[out.track](out, **kwargs)
