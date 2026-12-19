"""method name -> adapter -> track. An external method joins MirageBench by registering here,
with no change to any runner."""

from __future__ import annotations

from typing import Callable, Dict, NamedTuple, Optional

from .schema import BLOCKED_TRACKS, TRACKS


class Registration(NamedTuple):
    name: str
    track: str
    family: str                 # rule-based | statistical | ml | dl | fm ; a label, not a branch
    adapter: Callable           # (BenchmarkInstance, config) -> TypedOutput
    returned_object: str        # human-readable, for the method summary table
    native_target: Optional[str]     # what the METHOD itself claims, or None
    upstream: Optional[str] = None   # repo@commit for a vendored method


_REGISTRY: Dict[str, Registration] = {}


def register(reg: Registration) -> Registration:
    if reg.track not in TRACKS:
        raise ValueError(f"{reg.name}: unknown track {reg.track!r}")
    if reg.track in BLOCKED_TRACKS:
        raise ValueError(
            f"{reg.name}: the {reg.track!r} track is blocked. Its truth projection has not been "
            "derived for this generator, so registering a member would let an experiment run "
            "against a truth we have not shown to be correct.")
    if reg.name in _REGISTRY:
        raise ValueError(f"{reg.name} is already registered")
    _REGISTRY[reg.name] = reg
    return reg


def get(name: str) -> Registration:
    if name not in _REGISTRY:
        raise KeyError(f"{name!r} is not registered; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name]
