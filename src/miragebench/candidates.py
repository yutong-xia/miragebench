"""Candidate edge space: directed ``(source, target, lag)`` edges over the node-time grid,
where lag >= 1 is lagged (self-loops kept) and lag 0 is contemporaneous with ``src != tgt``.
"""

from __future__ import annotations

from typing import List, Tuple

Edge = Tuple[int, int, int]


def build_candidate_edges(
    n_nodes: int,
    max_lag: int,
    contemporaneous: bool = False,
) -> List[Edge]:
    """Enumerate the candidate edge set, ordered lag-major then source then target."""
    if n_nodes < 1:
        raise ValueError(f"n_nodes must be >= 1, got {n_nodes}")
    if max_lag < 0:
        raise ValueError(f"max_lag must be >= 0, got {max_lag}")

    edges: List[Edge] = []
    if contemporaneous:
        for src in range(n_nodes):
            for tgt in range(n_nodes):
                if src != tgt:
                    edges.append((src, tgt, 0))
    for lag in range(1, max_lag + 1):
        for src in range(n_nodes):
            for tgt in range(n_nodes):
                edges.append((src, tgt, lag))
    return edges


def candidate_space_size(n_nodes: int, max_lag: int, contemporaneous: bool = False) -> int:
    """Size of the candidate space without materializing it."""
    size = n_nodes * n_nodes * max_lag
    if contemporaneous:
        size += n_nodes * (n_nodes - 1)
    return size
