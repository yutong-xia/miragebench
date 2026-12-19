"""Dataset loader returning an ``STSCM``: record array, lagged ``(source, target, lag)`` truth,
and spatial metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .scm import STSCM, generate_st_scm

SUPPORTED_DATASETS = ("semi_synthetic",)


def load_dataset(name: str, *, seed: int = 0, data_root: Optional[Path] = None, **kwargs) -> STSCM:
    """``name`` must be ``semi_synthetic``, the only source here, sampled in process per ``seed``;
    ``**kwargs`` go to ``scm.generate_st_scm``, ``data_root`` is unused. Else ``ValueError``."""
    del data_root
    if name == "semi_synthetic":
        return generate_st_scm(seed=seed, **kwargs)
    raise ValueError(
        f"unknown dataset {name!r}; this release supports "
        f"{' | '.join(SUPPORTED_DATASETS)} only"
    )
