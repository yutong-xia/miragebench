"""Replicated empirical-recovery classification used by MirageBench."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class RecoveryProtocol:
    """The complete comparison family required for a recovery classification."""

    selectors: tuple[str, ...]
    n_values: tuple[int, ...]
    h_values: tuple[int, ...]
    repetitions: int
    confounding_strength: float
    q: float = 0.1
    alpha: float = 0.05
    bootstrap_samples: int = 10_000
    conservative_power: float = 0.9

    def __post_init__(self) -> None:
        if not self.selectors or any(not isinstance(s, str) or not s for s in self.selectors):
            raise ValueError("selectors must be a non-empty sequence of non-empty names")
        if len(set(self.selectors)) != len(self.selectors):
            raise ValueError("selectors must be unique")
        if not self.n_values or any(not isinstance(v, (int, np.integer)) or isinstance(v, bool)
                                    or int(v) < 2 for v in self.n_values):
            raise ValueError("n_values must contain integers >= 2")
        if any(left >= right for left, right in zip(self.n_values, self.n_values[1:])):
            raise ValueError("n_values must be unique and strictly increasing")
        if not self.h_values or any(not isinstance(v, (int, np.integer)) or isinstance(v, bool)
                                    or int(v) < 1 for v in self.h_values):
            raise ValueError("h_values must contain positive integers")
        if len(set(self.h_values)) != len(self.h_values):
            raise ValueError("h_values must be unique")
        if (not isinstance(self.repetitions, (int, np.integer))
                or isinstance(self.repetitions, bool) or int(self.repetitions) < 2):
            raise ValueError("repetitions must be an integer >= 2")
        if (not isinstance(self.bootstrap_samples, (int, np.integer))
                or isinstance(self.bootstrap_samples, bool) or int(self.bootstrap_samples) < 1):
            raise ValueError("bootstrap_samples must be a positive integer")
        if not np.isfinite(self.confounding_strength) or self.confounding_strength < 0:
            raise ValueError("confounding_strength must be finite and non-negative")
        if not np.isfinite(self.q) or not 0 < self.q < 1:
            raise ValueError("q must be finite and strictly between 0 and 1")
        if not np.isfinite(self.alpha) or not 0 < self.alpha < 1:
            raise ValueError("alpha must be finite and strictly between 0 and 1")
        if (not np.isfinite(self.conservative_power)
                or not 0 <= self.conservative_power <= 1):
            raise ValueError("conservative_power must be finite and in [0, 1]")


def _bootstrap(values: np.ndarray, n_boot: int) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _test_cell(values: np.ndarray, protocol: RecoveryProtocol) -> dict:
    if len(values) != protocol.repetitions:
        raise ValueError(f"cell has {len(values)} runs; expected exactly {protocol.repetitions}")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("FDP values must be finite and in [0, 1]")
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    tol = 1e-12 * max(1.0, abs(mean))
    if sd <= tol:
        p_value = 1.0 if abs(mean - protocol.q) <= tol else 0.0
    else:
        statistic = (mean - protocol.q) / (sd / np.sqrt(len(values)))
        p_value = float(2.0 * stats.t.sf(abs(statistic), df=len(values) - 1))
    return {"mean_fdp": mean, "p_value": p_value,
            "ci95": _bootstrap(values, protocol.bootstrap_samples)}


# Restates the step-down rule of Holm, Scandinavian Journal of Statistics 1979; no code is copied.
def _holm(p_values: Mapping[tuple, float], alpha: float) -> dict[tuple, bool]:
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("Holm alpha must be finite and strictly between 0 and 1")
    invalid = [key for key, value in p_values.items()
               if not np.isfinite(value) or not 0 <= float(value) <= 1]
    if invalid:
        raise ValueError(f"Holm p-values must be finite and in [0, 1]; invalid keys: {invalid}")
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    rejected, stopped = {}, False
    for index, (key, p_value) in enumerate(ordered):
        if stopped or p_value > alpha / (len(ordered) - index):
            stopped, rejected[key] = True, False
        else:
            rejected[key] = True
    return rejected


def _boundary(status_by_n: Mapping[int, str], n_values: Sequence[int]) -> int | str:
    recovered = [status_by_n[n] == "RECOVERED" for n in n_values]
    first = next((index for index, value in enumerate(recovered) if value), None)
    if first is None:
        return "unresolved" if "UNRESOLVED" in status_by_n.values() else f">{max(n_values)}"
    if not all(recovered[first:]):
        return "nonmonotone (cells only)"
    return int(n_values[first])


def classify_recovery(records: Iterable[Mapping], protocol: RecoveryProtocol) -> dict:
    """Classify a complete replicated grid; partial families are rejected, not weakened."""
    fdp, power = defaultdict(dict), defaultdict(dict)
    for row in records:
        if float(row["confounding_strength"]) != protocol.confounding_strength:
            continue
        key = (str(row["selector"]), int(row["n_nodes"]), int(row["n_latent"]))
        run = int(row["run"])
        if run in fdp[key]:
            raise ValueError(f"duplicate run {run} in cell {key}")
        fdp_value = float(row["fdp"])
        if not np.isfinite(fdp_value) or not 0 <= fdp_value <= 1:
            raise ValueError(f"FDP for cell {key}, run {run} must be finite and in [0, 1]")
        fdp[key][run] = fdp_value
        if row.get("power") not in (None, ""):
            power_value = float(row["power"])
            if not np.isfinite(power_value) or not 0 <= power_value <= 1:
                raise ValueError(f"power for cell {key}, run {run} must be finite and in [0, 1]")
            power[key][run] = power_value

    expected = {(s, n, h) for s in protocol.selectors
                for n in protocol.n_values for h in protocol.h_values}
    missing = expected - set(fdp)
    extra = set(fdp) - expected
    if missing or extra:
        raise ValueError(f"comparison family mismatch: {len(missing)} missing, {len(extra)} extra cells")

    cells = {}
    for selector in protocol.selectors:
        tested = {}
        for n in protocol.n_values:
            for h in protocol.h_values:
                key = (selector, n, h)
                fdp_runs, power_runs = set(fdp[key]), set(power.get(key, {}))
                if power_runs and power_runs != fdp_runs:
                    raise ValueError(
                        f"power for cell {key} covers {len(power_runs)} of "
                        f"{len(fdp_runs)} prescribed runs; provide all runs or omit power")
                values = np.asarray([fdp[key][run] for run in sorted(fdp[key])], dtype=float)
                cell = _test_cell(values, protocol)
                cells[key] = cell
                tested[key] = cell["p_value"]
        rejected = _holm(tested, protocol.alpha)
        for key in tested:
            mean = cells[key]["mean_fdp"]
            cells[key]["status"] = (
                "RECOVERED" if rejected[key] and mean < protocol.q else
                "OFF-TARGET" if rejected[key] and mean > protocol.q else
                "UNRESOLVED"
            )
            values = power.get(key, {})
            mean_power = float(np.mean(list(values.values()))) if values else None
            cells[key]["mean_power"] = mean_power
            cells[key]["conservative_recovery"] = bool(
                cells[key]["status"] == "RECOVERED" and mean_power is not None
                and mean_power < protocol.conservative_power)

    boundaries = {}
    for selector in protocol.selectors:
        for h in protocol.h_values:
            statuses = {n: cells[(selector, n, h)]["status"] for n in protocol.n_values}
            boundaries[(selector, h)] = _boundary(statuses, protocol.n_values)
    return {"protocol": protocol, "cells": cells, "boundaries": boundaries}


__all__ = ["RecoveryProtocol", "classify_recovery"]
