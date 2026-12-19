"""CUTS+ as a pair-level comparator: the adapter around the vendored upstream.

Recomputes ``P = G @ sigmoid(GT)`` from the trained parameters, ``P[j, i]`` scoring ``j -> i``, and
withholds truth from training. CUTS+ emits no lag index, so results are pair-level only."""

# The model is CUTS+ (Cheng et al., AAAI 2024): https://github.com/jarrycyx/UNN, subdirectory
# CUTS_Plus/, MIT, vendored unmodified under ``third_party/cuts_plus/`` at a pinned commit. It is
# not our contribution; only this adapter is ours.

from __future__ import annotations

from .bench import pair as _pair

import json
import os
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .bench.schema import BenchmarkInstance, PairSummaryOutput

THIRD_PARTY = Path(__file__).resolve().parents[2] / "third_party" / "cuts_plus"
UPSTREAM_COMMIT = "f865146dd07d724a85c227dac2851463d76cd732"

# The approved config, byte for byte: an edited config does not run until this is updated to match.
APPROVED_CONFIG_SHA256 = "c34ed19280d6d6b0041ca75c93300dd1e7ccd7522a223f382e902de456c48d1f"


@dataclass
class PairScoreResult:
    scores: np.ndarray                      # (N, N); scores[j, i] is the score for j -> i
    method: str = "cuts_plus"
    meta: Dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.meta.setdefault("score_granularity", "pair")
        self.meta.setdefault("recovery_eligible", False)
        self.meta.setdefault("upstream_commit", UPSTREAM_COMMIT)


def collapse_truth_to_pairs(true_edges: Sequence[Tuple[int, int, int]]) -> set:
    """Lag-resolved truth -> pair-level truth, where a pair with several true lags counts once."""
    return {(int(j), int(i)) for (j, i, _tau) in true_edges}


def pair_universe_size(n_nodes: int) -> int:
    """|C_pair|: ordered pairs, self-pairs included, as in the lagged candidate set."""
    return int(n_nodes) ** 2


def pair_chance_floor(true_edges: Sequence[Tuple[int, int, int]], n_nodes: int) -> float:
    """Per-cell pair-level chance floor, recomputed after collapsing truth to pairs."""
    universe = [(i, j) for i in range(n_nodes) for j in range(n_nodes)]
    return _pair.chance_floor(collapse_truth_to_pairs(true_edges), universe)


def pair_records(scores: np.ndarray) -> List[Dict]:
    n = scores.shape[0]
    return [{"edge": [j, i], "score": float(scores[j, i])}
            for j in range(n) for i in range(n)]


def pair_prevalence(true_edges: Sequence[Tuple[int, int, int]], n_nodes: int) -> float:
    """The classical |E*_pair|/|U| baseline, a different quantity from ``pair_chance_floor``."""
    return len(collapse_truth_to_pairs(true_edges)) / pair_universe_size(n_nodes)


def tie_averaged_average_precision(records: Sequence[Dict], truth: set) -> float:
    """Tie-averaged AP, schema adapter over the canonical implementation in ``bench.pair``."""
    if not records or not truth:
        return float("nan")
    scores = {tuple(r["edge"]): float(r["score"]) for r in records}
    positives = {tuple(e) for e in truth}
    return _pair.average_precision(scores, positives & set(scores))


def score_matrix_from_parameters(G: np.ndarray, GT_raw: np.ndarray) -> np.ndarray:
    """``P = G @ sigmoid(GT)``, with ``P[j, i]`` for j -> i. No transpose is applied, since
    upstream's ``Graph`` is already ``[cause, effect]``."""
    prob = 1.0 / (1.0 + np.exp(-np.asarray(GT_raw, dtype=float)))
    return np.asarray(G, dtype=float).dot(prob)


REQUIRED_CONFIG_KEYS = ("upstream", "benchmark", "cuts_plus", "reproduc", "reporting")


class ConfigNotApproved(RuntimeError):
    """Raised when no approved config is supplied, or the one supplied is not usable."""


def load_approved_config(path, *, require_sha: Optional[str] = None,
                         require_clean_checkout: bool = False) -> Tuple[Dict, Dict]:
    """Return ``(config, provenance)``, raising ``ConfigNotApproved`` rather than defaulting to
    upstream. ``require_sha`` pins the config bytes by sha256, ``require_clean_checkout`` the tree."""
    import hashlib
    import subprocess

    import yaml

    if path is None:
        raise ConfigNotApproved(
            "no approved config supplied. This comparator does not run on upstream defaults; "
            "pass the frozen configs/cutsplus.yaml explicitly.")
    path = Path(path)
    if not path.is_file():
        raise ConfigNotApproved(f"approved config not found at {path}")
    raw = path.read_bytes()
    cfg = yaml.safe_load(raw)
    if not isinstance(cfg, dict):
        raise ConfigNotApproved(f"{path} did not parse to a mapping")
    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in cfg]
    if missing:
        raise ConfigNotApproved(f"{path} is missing required sections {missing}")
    if cfg["upstream"].get("commit") != UPSTREAM_COMMIT:
        raise ConfigNotApproved(
            f"config pins upstream {cfg['upstream'].get('commit')!r} but the vendored tree is "
            f"{UPSTREAM_COMMIT!r}")
    digest = hashlib.sha256(raw).hexdigest()
    if require_sha is not None and digest != require_sha:
        raise ConfigNotApproved(
            f"{path} has sha256 {digest}, not the approved {require_sha}. The frozen configuration "
            "was edited; approving a change means updating APPROVED_CONFIG_SHA256 deliberately.")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(path.parent),
                                capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=str(path.parent),
                               capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        commit, dirty = "", "unknown"
    # Blocks only what can change execution: a modified tracked file, or a shadowing untracked one.
    if require_clean_checkout:
        blocking = []
        for line in dirty.splitlines():
            code_, _, name = line.partition(" ")
            name = name.strip().strip('"')
            if not code_.startswith("??"):
                blocking.append(f"modified: {name}")
            elif name.endswith((".py", ".yaml", ".yml")) and name.startswith((
                    "src/", "scripts/", "configs/", "third_party/",
                    "release/src/", "release/scripts/", "release/configs/",
                    "release/third_party/")):
                blocking.append(f"untracked and importable: {name}")
        if blocking:
            raise ConfigNotApproved(
                "CUTS+ runs from a clean checkout only. These would change what executes:\n  "
                + "\n  ".join(blocking[:20]))
    prov = {
        "config_path": str(path),
        "config_sha256": digest,
        "tracked_files_modified": sum(1 for l in dirty.splitlines()
                                      if not l.startswith("??")),
        "untracked_paths": sum(1 for l in dirty.splitlines() if l.startswith("??")),
        "repo_commit": commit,
        "upstream_commit": UPSTREAM_COMMIT,
        "summary": {
            "input_step": cfg["cuts_plus"]["input_step"],
            "total_epoch": cfg["cuts_plus"]["total_epoch"],
            "group_policy": cfg["cuts_plus"]["group_policy"],
            "wall_clock_cap_seconds": cfg["reporting"]["wall_clock_cap_seconds"],
            "checkpoint": cfg["reporting"]["checkpoint"],
        },
    }
    return cfg, prov


def resolve_auto(cfg: Dict, n_nodes: int) -> Dict:
    """Every ``auto`` becomes a plain int here, so upstream never fills one in unrecorded."""
    out = {k: v for k, v in cfg["cuts_plus"].items()}
    out["n_nodes"] = int(n_nodes)
    if out.get("n_groups") == "auto":
        if n_nodes % 4 != 0:
            raise ValueError(f"the n_groups = N/4 rule needs N divisible by 4, got {n_nodes}")
        out["n_groups"] = int(n_nodes // 4)
    out["n_groups"] = int(out["n_groups"])
    out.pop("causal_thres", None)          # ours, not upstream's; the model must not see it
    out["_cudnn_deterministic"] = bool(cfg["reproduc"]["deterministic"])
    out["_cudnn_benchmark"] = bool(cfg["reproduc"]["benchmark"])
    for k, v in out.items():
        if v == "auto":
            raise ValueError(f"unresolved 'auto' left in the upstream args for {k!r}")
    return out


def run_cell(record: np.ndarray, *, cfg: Dict, seed: int, work_dir, device: str = "cuda",
             cap_seconds: Optional[int] = None, epoch_override: Optional[int] = None) -> Dict:
    """Train one cell in its own process group under a wall-clock cap. On timeout the whole group
    is killed, and a capped cell yields no scores and is never read."""
    import subprocess

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    opt = resolve_auto(cfg, n_nodes=record.shape[1])
    if epoch_override is not None:
        opt["total_epoch"] = int(epoch_override)
    cap = int(cfg["reporting"]["wall_clock_cap_seconds"] if cap_seconds is None else cap_seconds)

    rec_path, opt_path = work / "record.npy", work / "opt.json"
    out_path = work / "result.json"
    # Clear a previous attempt's files, so no partial result can be adopted by a later one.
    for stale in (out_path, out_path.with_suffix(".scores.npy"), out_path.with_suffix(".tmp"),
                  out_path.with_suffix(".scores.npy.tmp.npy")):
        if stale.exists():
            stale.unlink()
    np.save(rec_path, np.asarray(record, dtype=float))
    opt_path.write_text(json.dumps(opt, indent=1))

    cmd = [sys.executable, str(Path(__file__).with_name("cutsplus_worker.py")),
           "--record", str(rec_path), "--opt", str(opt_path), "--out", str(out_path),
           "--log-dir", str(work / "upstream_log"), "--seed", str(seed), "--device", device]
    t0 = time.time()
    # start_new_session: the child's own process group is what makes the kill reach every descendant.
    proc = subprocess.Popen(cmd, start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        stdout, _ = proc.communicate(timeout=cap)
        status = "ok" if proc.returncode == 0 else "failed"
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        stdout, _ = proc.communicate()
        status = "capped"
    elapsed = time.time() - t0

    result = {"status": status, "elapsed_s": round(elapsed, 2), "cap_seconds": cap,
              "returncode": proc.returncode, "seed": seed}
    if status == "capped":
        # Refuse to read anything the worker may have left: a capped cell has no result.
        result["scores_available"] = False
        result["note"] = "killed at the cap; no partial result is saved or scored"
        return result
    if status == "failed":
        result["stdout_tail"] = (stdout or "")[-2000:]
        return result
    result.update(json.loads(out_path.read_text()))
    result["status"] = "ok"
    result["scores_available"] = out_path.with_suffix(".scores.npy").is_file()
    return result


def run_cuts_plus(record: np.ndarray, *, config_path=None, **kwargs) -> Dict:
    """Entry point. Requires an approved config; never falls back to upstream defaults."""
    cfg, prov = load_approved_config(config_path)
    out = run_cell(record, cfg=cfg, **kwargs)
    out["provenance"] = prov
    return out


def run_cuts_plus_typed(instance: BenchmarkInstance, *, config_path, seed: int, work_dir,
                        device: str = "cuda", cap_seconds: Optional[int] = None,
                        epoch_override: Optional[int] = None) -> PairSummaryOutput:
    """Run CUTS+ and convert its pair-score artifact to a typed POLE output; a failed or capped
    worker raises. Source-checkout only, since the upstream tree stays out of the wheel."""
    result = run_cuts_plus(
        instance.record,
        config_path=config_path,
        seed=seed,
        work_dir=work_dir,
        device=device,
        cap_seconds=cap_seconds,
        epoch_override=epoch_override,
    )
    if result.get("status") != "ok" or not result.get("scores_available"):
        detail = result.get("stdout_tail") or result.get("note") or "no score artifact"
        raise RuntimeError(f"CUTS+ did not produce a score matrix: {result.get('status')}: {detail}")
    scores_path = Path(work_dir) / "result.scores.npy"
    scores = np.asarray(np.load(scores_path), dtype=float)
    expected = (instance.n_nodes, instance.n_nodes)
    if scores.shape != expected or not np.isfinite(scores).all():
        raise RuntimeError(f"CUTS+ score matrix has shape {scores.shape}; expected {expected}")
    return PairSummaryOutput(
        method="cuts_plus",
        track="pair-summary",
        scores=scores,
        meta={**result, "score_orientation": "larger-is-stronger", "truth_seen": False},
    )


__all__ = [
    "ConfigNotApproved",
    "PairScoreResult",
    "load_approved_config",
    "run_cuts_plus",
    "run_cuts_plus_typed",
    "score_matrix_from_parameters",
]
