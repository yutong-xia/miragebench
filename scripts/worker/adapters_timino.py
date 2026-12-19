"""TiMINo, run in its own R environment against upstream's unmodified release.

A process boundary rather than a function call: the record goes to a temporary file, timino_run.R
runs under an isolated R environment, and the encoded adjacency comes back. TiMINo reports no pair
score and no lag index, so both arrays are zeros under ``no_pair_score`` and ``lag_collapsed``.
"""
# Orientation is [cause, effect] and needs no transpose: entry (i,j) == 1 means i influences j
# (timino_causality.R:28), and the accepted path writes the parent set into the sink column (:555,
# and :457 on the alpha = 0 branch).
# The copy used here is upstream's own release, not the widely vendored one whose two refusal
# lines are modified; the markers below are checked before every run.
# TiMINo's R code is upstream's own release,
# https://people.tuebingen.mpg.de/jpeters/onlineCodeTimino.zip, sha256
# acc67851cbbd224c4d6fc25503c20b050b4d93e9de02ece8eb6ffb00a2e082fa, BSD-2-Clause per its own
# COPYING file. It is neither vendored nor redistributed here and is not our contribution; only
# this adapter is ours.
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
CODE = HERE.parents[2]
VENDOR = Path(os.environ.get("MIRAGEBENCH_VENDOR_DIR", CODE / "vendor")).resolve()
TIMINO_DIR = VENDOR / "codeTimino"
RUNNER = HERE.parent / "timino_run.R"

# ---------------------------------------------------------------------------- fixed settings

# Upstream's own example value, the single ``timino_dag`` call in its ``exp_simple.R``. It is
# also the refusal switch, and never zero: at alpha = 0 upstream always returns a full DAG.
TIMINO_ALPHA = 0.05
TIMINO_MAX_LAG = 2                  # the generator's max_lag
TIMINO_MODEL = "traints_linear"     # the generator's dynamics are linear
TIMINO_INDTEST = "indtestts_crosscov"   # upstream's default
TIMINO_INSTANT = 0                  # instantaneous effects are outside the candidate universe
TIMINO_CONFOUNDER_CHECK = 0         # keeps refusal a whole-graph verdict, which is what is counted

SENTINEL_NA = -9                    # must agree with timino_run.R

# The two lines a modified copy changes, at their line numbers in upstream's release. A patched
# copy produces a plausible full grid with a refusal rate of exactly zero.
UNMODIFIED_MARKERS = {390: "stopit <- TRUE", 508: "if(1==1)"}

def _rscript() -> str:
    p = os.environ.get("MIRAGE_TIMINO_RSCRIPT") or shutil.which("Rscript")
    if not p or not Path(p).exists():
        raise RuntimeError("Rscript was not found; activate the TiMINo R environment or set "
                           "MIRAGE_TIMINO_RSCRIPT")
    return p


def _assert_unmodified() -> str:
    """Fail if the vendored copy is not upstream's own, and return its sha256 digest."""
    src = TIMINO_DIR / "timino_causality.R"
    if not src.exists():
        raise RuntimeError(f"the authors' TiMINo release is not unpacked at {TIMINO_DIR}")
    text = src.read_text().splitlines()
    for lineno, marker in UNMODIFIED_MARKERS.items():
        got = text[lineno - 1].strip() if lineno <= len(text) else "<past end of file>"
        if got != marker:
            raise RuntimeError(
                f"{src.name}:{lineno} reads {got!r}, expected {marker!r}. This copy is not the "
                f"authors' unmodified release; a copy with `stopit <- FALSE` or `if(1==0)` here "
                f"cannot refuse, and refusal is the quantity being measured.")
    return hashlib.sha256(src.read_bytes()).hexdigest()


def _parse_kv(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _classify(code: np.ndarray | None) -> str:
    """The refusal taxonomy, read off the encoded matrix. ``None`` is the scalar-NA case."""
    if code is None:
        return "full"                                   # scalar NA: one of the two refusal paths
    if bool((code == SENTINEL_NA).all()):
        return "full"                                   # every entry NA: the final test failed
    if bool(((code == SENTINEL_NA) | (code == -1)).any()):
        return "partial"                                # NA or -1 cells: refusal on those pairs
    return "none"


def run_timino(X: np.ndarray, max_lag: int, seed: int) -> dict:
    """One TiMINo cell. Returns the worker's standardized dict; never sees ground truth."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"expected a (T, N) record, got shape {X.shape}")
    n = X.shape[1]
    if int(max_lag) != TIMINO_MAX_LAG:
        raise ValueError(f"this adapter supports max_lag={TIMINO_MAX_LAG} only, got "
                         f"{max_lag}")
    digest = _assert_unmodified()

    env = dict(os.environ)
    # A resource setting, not a hyperparameter: an unbounded R BLAS oversubscribes a wide host.
    threads = os.environ.get("MIRAGE_TIMINO_THREADS", "8")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        env[var] = threads
    timeout = os.environ.get("MIRAGE_TIMINO_TIMEOUT_S")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        rec, res = td / "record.txt", td / "result.txt"
        np.savetxt(rec, X, fmt="%.17g")
        cmd = [_rscript(), "--vanilla", str(RUNNER), str(TIMINO_DIR), str(rec), str(res),
               repr(TIMINO_ALPHA), str(TIMINO_MAX_LAG), str(TIMINO_INSTANT),
               str(TIMINO_CONFOUNDER_CHECK), str(int(seed))]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                                  timeout=float(timeout) if timeout else None)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"TiMINo exceeded the {timeout}s cap at N={n}, T={X.shape[0]}")
        if proc.returncode != 0 or not res.exists():
            raise RuntimeError(f"Rscript failed (rc={proc.returncode}): "
                               f"{(proc.stderr or proc.stdout)[-600:]}")

        kv = _parse_kv(res)
        if kv.get("kind") == "scalar":
            if int(kv.get("scalar_code", "0")) != SENTINEL_NA:
                raise RuntimeError(f"timino_dag returned a non-NA scalar {kv.get('scalar_code')!r}, "
                                   f"which is not a documented return value")
            code = None
        else:
            code = np.loadtxt(Path(str(res) + ".mat"), dtype=int, ndmin=2)
            if code.shape != (n, n):
                raise RuntimeError(f"TiMINo returned a {code.shape} matrix for an N={n} record")

    refusal = _classify(code)
    if code is None:
        # The scalar path returns no matrix, so there are no cells to count; `refusal` and
        # `return_kind` carry the verdict.
        selected = np.zeros((n, n), dtype=bool)
        n_na = 0
        n_neg = 0
    else:
        # An NA or a -1 is a declined pair, never a selected one, and never a silent zero.
        selected = code == 1
        n_na = int((code == SENTINEL_NA).sum())
        n_neg = int((code == -1).sum())

    return {
        # No pair score exists; the flag stops a downstream AUPR being built from the zeros.
        "pair_score": np.zeros((n, n), dtype=float),
        "lag_argmax": np.zeros((n, n), dtype=int),
        "selected": selected,
        "meta": {
            "refusal": refusal,
            "no_pair_score": True,
            "lag_collapsed": True,
            "alpha": TIMINO_ALPHA,
            "max_lag": TIMINO_MAX_LAG,
            "model": TIMINO_MODEL,
            "indtest": TIMINO_INDTEST,
            "instant": TIMINO_INSTANT,
            "confounder_check": TIMINO_CONFOUNDER_CHECK,
            "seed": int(seed),
            "orientation": "[cause, effect] as returned; timino_causality.R:28 and :555",
            "n_selected": int(selected.sum()),
            "n_na_cells": n_na,
            "n_minus_one_cells": n_neg,
            "return_kind": "scalar_NA" if code is None else "matrix",
            "r_version": kv.get("r_version", "?"),
            "r_elapsed_s": float(kv.get("elapsed_s", "nan")),
            "blas_threads": threads,
            "timino_causality_sha256": digest[:12],
        },
    }
