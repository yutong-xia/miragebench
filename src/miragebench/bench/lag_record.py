"""Per-cell storage of the unreduced per-(pair, lag) values, before any folding or argmax.

Policy lives in ``pair.lag_maximizers`` and ``pair.lag_accuracy``; this module only stores.
"""

from __future__ import annotations

import json
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

SCHEMA = "lagrec-1"

# Arrays are (P, L) over `pairs` x lag, except `evaluated`, which is (P,). NaN in `lag_values` marks
# a lag the method reported nothing for; `orientation` is stored because a maximizer set cannot be
# recomputed without it. `score`, `lag`, `selected` and `truth` repeat an earlier schema.


def write_cell(path, *, pairs: Sequence[Tuple[int, int]], max_lag: int,
               score: Dict[Tuple[int, int], float],
               lag_values: Dict[Tuple[int, int, int], float],
               maximizers: Dict[Tuple[int, int], Tuple[int, ...]],
               lagged_selected: Iterable[Tuple[int, int, int]],
               evaluated: Iterable[Tuple[int, int]],
               truth_pairs: Iterable[Tuple[int, int]],
               orientation: str, lag_source: str, meta: Optional[dict] = None) -> None:
    """Write one cell's unreduced lag record. Every array is indexed by ``pairs`` order."""
    pairs = [tuple(int(x) for x in p) for p in pairs]
    idx = {p: k for k, p in enumerate(pairs)}
    P, L = len(pairs), int(max_lag)
    vals = np.full((P, L), np.nan, dtype=np.float64)
    for (j, i, tau), v in lag_values.items():
        k = idx.get((int(j), int(i)))
        if k is not None and 1 <= int(tau) <= L:
            vals[k, int(tau) - 1] = float(v)
    mx = np.zeros((P, L), dtype=bool)
    rep = np.zeros(P, dtype=np.int8)
    for p, lags in maximizers.items():
        k = idx.get(tuple(int(x) for x in p))
        if k is None:
            continue
        keep = sorted({int(t) for t in np.atleast_1d(lags) if 1 <= int(t) <= L})
        for t in keep:
            mx[k, t - 1] = True
        if keep:
            rep[k] = keep[0]
    lsel = np.zeros((P, L), dtype=bool)
    for e in lagged_selected:
        j, i, tau = (int(x) for x in e)
        k = idx.get((j, i))
        if k is not None and 1 <= tau <= L:
            lsel[k, tau - 1] = True
    ev = np.asarray([p in set(evaluated) for p in pairs], dtype=bool)
    np.savez_compressed(
        path,
        pairs=np.asarray(pairs, dtype=np.int32),
        score=np.asarray([float(score.get(p, np.nan)) for p in pairs], dtype=np.float64),
        lag=rep,
        selected=ev,
        truth=np.asarray(sorted(tuple(int(x) for x in t) for t in truth_pairs),
                         dtype=np.int32).reshape(-1, 2),
        lag_values=vals,
        maximizers=mx,
        lagged_selected=lsel,
        evaluated=ev,
        meta=json.dumps({"schema": SCHEMA, "orientation": orientation, "lag_source": lag_source,
                         "max_lag": L, **(meta or {})}, sort_keys=True))


