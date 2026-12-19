"""Typed method outputs: the object each track is scored on. No scoring and no truth live here."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Edge = Tuple[int, int, int]        # (source j, target i, lag tau), tau >= 1
Pair = Tuple[int, int]             # (source j, target i)

TRACKS = ("lagged-set", "lagged-score", "pair-summary", "structured-graph")
# structured-graph is declared but blocked: its latent-projected truth is not derived here.
BLOCKED_TRACKS = ("structured-graph",)


@dataclass(frozen=True)
class BenchmarkInstance:
    """Everything a method may see; ``__post_init__`` rejects truth-bearing metadata keys."""

    record: np.ndarray                       # (T, N) observed series
    n_nodes: int
    max_lag: int
    candidate_edges: Sequence[Edge]          # the frozen universe C
    metadata: Dict = field(default_factory=dict)   # layout, distances; never truth

    def __post_init__(self) -> None:
        banned = {"true_edges", "e_star", "theta", "latent", "latent_series", "confounder_loadings"}
        leaked = banned & set(self.metadata)
        if leaked:
            raise ValueError(f"metadata may not carry ground truth; found {sorted(leaked)}")


@dataclass
class TypedOutput:
    """Base: what a method returned, and what it is entitled to be scored on."""

    method: str
    track: str
    meta: Dict = field(default_factory=dict)

    @property
    def recovery_eligible(self) -> bool:
        """Only a selected set over the lagged universe may receive a recovery verdict."""
        return False

    def __post_init__(self) -> None:
        if self.track not in TRACKS:
            raise ValueError(f"unknown track {self.track!r}; expected one of {TRACKS}")


@dataclass
class LaggedSetOutput(TypedOutput):
    """A selected set of lagged edges, optionally with per-candidate scores. Recovery eligible."""

    selected: Sequence[Edge] = ()
    per_edge: List[Dict] = field(default_factory=list)
    score_key: Optional[str] = None
    native_level: Optional[float] = None     # the level the method declares, if it declares one

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.track != "lagged-set":
            raise ValueError("LaggedSetOutput must declare the lagged-set track")

    @property
    def recovery_eligible(self) -> bool:
        return True


@dataclass
class LaggedScoreOutput(TypedOutput):
    """A continuous score for every candidate lagged edge, and no selected set."""

    scores: Dict[Edge, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.track != "lagged-score":
            raise ValueError("LaggedScoreOutput must declare the lagged-score track")


@dataclass
class PairSummaryOutput(TypedOutput):
    """A pair-level score matrix with no lag index. Scored on the collapsed truth only."""

    scores: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.track != "pair-summary":
            raise ValueError("PairSummaryOutput must declare the pair-summary track")
