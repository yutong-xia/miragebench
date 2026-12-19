"""The method roster: one row per method the benchmark knows about.

A row records family, environment, the object the implementation natively returns, whether it
carries a per-candidate score, and how that score reads. Rows are ordered by family.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class Member:
    """One roster row; ``pair_capable`` is the output form, never a judgement about the score."""

    name: str
    family: str
    environment: str                # "core", an optional group name, or "worker"
    output: str                     # what the method natively returns
    pair_capable: Optional[bool]
    orientation: Optional[str]      # larger-is-stronger, or p-value
    note: str = ""


ROSTER: Tuple[Member, ...] = (
    Member("SIS", "marginal screening", "core", "lagged set + scores", True,
           "larger-is-stronger"),
    Member("Knockoffs", "selective inference", "core", "lagged set + scores", True,
           "larger-is-stronger", "knockpy read only when a condition sets use_knockpy"),
    Member("CPSS", "selective inference", "core", "lagged set + selection probability", True,
           "larger-is-stronger"),
    Member("Spectral deconf.", "deconfounding", "core", "lagged set + scores", True,
           "larger-is-stronger"),
    Member("ParCorr–BH comparator", "constraint", "core", "lagged set + p-values", True,
           "p-value",
           "one partial-correlation test per candidate lagged edge, conditioning on the "
           "target's own lags, then Benjamini-Hochberg at alpha=0.1; not an upstream PCMCI+ "
           "or PCMCI implementation; the pcmci_ci condition, core for the linear CI backend, "
           "pcmci for the Tigramite one"),
    Member("PCMCI", "constraint", "pcmci", "lagged set + p-values", True, "p-value"),
    Member("F-PCMCI", "constraint", "worker", "lagged set + p-values", True, "p-value",
           "needs IDTxl and a JVM; runs in its own environment"),
    Member("oCSE", "constraint", "worker", "lagged set + causation entropy", True,
           "larger-is-stronger", "runs in its own environment"),
    Member("VAR", "Granger", "var", "lagged coefficients", True, "larger-is-stronger"),
    Member("MVGC", "Granger", "var", "conditional F test", True, "p-value"),
    Member("PWGC", "Granger", "var", "pairwise F test", True, "p-value"),
    Member("VARLiNGAM", "functional causal", "lingam", "lagged coefficients", True,
           "larger-is-stronger", "pip install lingam, best given its own environment"),
    Member("TiMINo", "functional causal", "worker", "lagged set, or a refusal", False,
           None, "upstream R release; operating-point layer only"),
    Member("Neural Granger", "neural Granger", "neural", "lagged scores + exact-zero support",
           True, "larger-is-stronger", "cMLP, CV-selected variant; the cLSTM is a separate row"),
    Member("GVAR", "neural Granger", "worker", "lagged scores", True,
           "larger-is-stronger", "requires an external upstream clone"),
    Member("TCDF", "neural Granger", "worker", "pair existence + one delay", True,
           "larger-is-stronger", "requires an external upstream clone"),
    Member("CUTS+", "neural", "worker", "pair score matrix", True, "larger-is-stronger"),
    Member("CUTS", "neural", "worker", "lagged score matrix", True, "larger-is-stronger",
           "requires an external upstream clone"),
    Member("NTS-NOTEARS", "neural structure", "worker", "lagged adjacency weights",
           True, "larger-is-stronger", "requires an external upstream clone"),
    Member("DYNOTEARS", "score-based", "worker", "lagged adjacency weights", True,
           "larger-is-stronger", "needs causalnex; runs in its own environment"),
    Member("TSCI", "topology", "worker", "pair score", True, "larger-is-stronger",
           "requires an external upstream clone"),
    Member("JRNGC", "neural Granger", "worker", "lagged scores", True,
           "larger-is-stronger", "requires an external upstream clone"),
    Member("Neural Granger (cLSTM)", "neural Granger", "worker", "pair score matrix",
           True, "larger-is-stronger", "pair layer only; emits no lag index"),
)


def by_name(name: str) -> Member:
    """Resolve a member of ``ROSTER`` by name."""
    for m in ROSTER:
        if m.name == name:
            return m
    raise KeyError(f"{name!r} is not in the roster")
