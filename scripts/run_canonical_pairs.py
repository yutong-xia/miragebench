"""Run one roster method over the canonical slice and score it on directed pairs.

Each record is read from file and hashed against the manifest before the method sees it, and each
method writes its own CSV, so a partial run leaves a missing file rather than a corrupted table."""
from __future__ import annotations

import argparse
import atexit
import csv
import hashlib
import os
import importlib.util
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from miragebench.bench import pair as P
from miragebench.bench import lag_record as LR
from miragebench.bench import roster as RS
from miragebench.candidates import build_candidate_edges
from miragebench.datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]

import make_canonical_records as CANON                                   # noqa: E402

OUT = ROOT / "runs_canonical"

# The numerical stack every committed lagged-set number was produced under, asserted not assumed.
PINNED_STACK = {"numpy": "1.26.4", "scipy": "1.11.4", "scikit-learn": "1.2.2"}


# A method whose dependencies cannot be satisfied inside the pinned dependency versions runs
# in its own environment, registered here with its reason; an unregistered mismatch is still refused.
STACK_EXCEPTIONS = {
    "VARLiNGAM": ("lingam declares scikit-learn>=1.6, above the pinned version. It runs under "
                  "the pinned stack too, but running a package against a requirement it declares "
                  "unsatisfied is a risk taken for nothing when a separate environment is free."),
}


def assert_pinned_stack(method: str) -> dict:
    """Refuse to produce a canonical row from a stack this method has no licence to run under."""
    import numpy as _np
    import scipy as _sp
    import sklearn as _sk
    got = {"numpy": _np.__version__, "scipy": _sp.__version__, "scikit-learn": _sk.__version__}
    bad = {k: (v, PINNED_STACK[k]) for k, v in got.items() if v != PINNED_STACK[k]}
    if bad and method in STACK_EXCEPTIONS:
        print(f"[stack] {method} runs in its own environment by registration: "
              f"{STACK_EXCEPTIONS[method]}")
        return got
    if bad:
        have = ", ".join(f"{k} {h}" for k, (h, w) in bad.items())
        pinned = ", ".join(f"{k} {PINNED_STACK[k]}" for k in bad)
        raise SystemExit(
            f"this interpreter has {have}, not the pinned {pinned} that every committed "
            "canonical result was produced under, so its output would not be comparable to them.")
    return got
BUDGETS = (CANON.N, 2 * CANON.N)          # the common budgets K in {N, 2N}

FIELDS = ["cell_id", "method", "c", "seed", "status", "elapsed_s", "orientation",
          "aupr_cross", "chance_cross", "prevalence_cross", "n_positive_cross",
          "aupr_self", "chance_self", "n_positive_self",
          "aupr_incl_self", "precision_at_k_40", "recall_at_k_40",
          "precision_at_k_80", "recall_at_k_80",
          "lag_accuracy", "lag_n_recovered", "lag_n_tied", "lag_basis",
          "n_scored", "record_sha256", "repo_commit", "detail"]

# Roster name -> the condition dict passed to the shared numerical path, which is wrapped here
# rather than reimplemented.
CONDITIONS = {
    # top_frac is the value the reported runs' configs use.
    "SIS":               {"name": "marginal_screen", "kind": "marginal_screen", "top_frac": 0.02},
    "Knockoffs":         {"name": "knockoff_screen", "kind": "knockoff_screen", "q": 0.1,
                          "statistic": "lasso", "aggregate": "knockoff_plus",
                          "n_subsample_blocks": 1, "block_frac": 1.0, "prune_k": None,
                          "use_knockpy": False},
    "CPSS":              {"name": "stability_selection", "kind": "stability_selection",
                          "n_subsamples": 50, "pi_thr": 0.6, "q_select": 3},
    "Spectral deconf.":  {"name": "spectral_deconfound", "kind": "spectral_deconfound", "q": 0.1,
                          "spectral_mode": "trim", "prune_k": None},
    "ParCorr–BH comparator": {"name": "pcmci_ci", "kind": "pcmci_ci"},
    "PCMCI":             {"name": "pcmci_plain", "kind": "pcmci_plain"},
    "MVGC":              {"name": "mvgc", "kind": "mvgc"},
    "PWGC":              {"name": "pwgc", "kind": "pwgc"},
}


def _runner():
    spec = importlib.util.spec_from_file_location(
        "_csweep_runner", ROOT / "scripts" / "run_csweep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# The frozen settings this runner applies, hashed, so a cell records its configuration and not
# only the commit that was checked out.
def _config_sha256() -> str:
    import hashlib
    payload = json.dumps({"conditions": CONDITIONS, "budgets": list(BUDGETS),
                          "canonical": {"N": CANON.N, "H": CANON.H, "T": CANON.T, "L": CANON.L,
                                        "c_grid": list(CANON.C_GRID),
                                        "seeds": list(CANON.SEEDS)},
                          "base": CANON.BASE}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def _adapter_sha256(method: str) -> str:
    """The source of the callable this method actually resolves to, not of the file holding it."""
    import hashlib
    import inspect
    fn = SCORE_ADAPTERS.get(method)
    if fn is None:
        return ""
    try:
        return hashlib.sha256(inspect.getsource(inspect.unwrap(fn)).encode()).hexdigest()
    except Exception:
        return ""


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def load_canonical(c: float, seed: int, manifest: dict):
    """Read the canonical record from its file, and prove the bytes are the manifest's.

    Read, never regenerated, since regeneration is exact within a machine and not across machines.
    A truth that differs from the manifest is a different instance, and refuses."""
    cid = CANON.cell_id(c, seed)
    row = manifest.get(cid)
    if row is None:
        raise SystemExit(f"{cid} is not in the canonical manifest; refusing to run")
    path = CANON.OUT / f"{cid}.npz"
    if not path.exists():
        raise SystemExit(f"missing the canonical record {path}. Generate it with "
                         f"scripts/make_canonical_records.py, or copy the set from a machine that "
                         f"has it; it is not regenerated here on purpose.")
    with np.load(path) as d:
        rec = np.ascontiguousarray(np.asarray(d["record"], dtype=np.float64))
    got = hashlib.sha256(rec.tobytes()).hexdigest()
    if got != row["record_sha256"]:
        raise SystemExit(f"{cid}: the record file's hash {got[:12]} is not the manifest's "
                         f"{row['record_sha256'][:12]}; the file has been altered")
    scm = load_dataset("semi_synthetic", seed=seed, **CANON.scm_config(c))
    truth = sorted(tuple(int(x) for x in e) for e in scm.true_edges)
    if hashlib.sha256(json.dumps(truth, separators=(",", ":")).encode()).hexdigest() \
            != row["truth_sha256"]:
        raise SystemExit(f"{cid}: the regenerated truth differs from the manifest, which is a "
                         f"different instance rather than rounding; refusing to run")
    scm.data = rec                     # the file's bytes, not this machine's rounding
    return scm, truth, cid, row["record_sha256"]


def run_condition_method(name: str, scm, seed: int):
    """Wrap the shared numerical path and return per-lag values plus their orientation."""
    rc = _runner()
    n_nodes, max_lag = int(scm.data.shape[1]), int(scm.meta["max_lag"])
    cand = build_candidate_edges(n_nodes, max_lag, contemporaneous=False)
    sel, per_edge, score_key, meta = rc.run_condition(
        dict(CONDITIONS[name]), scm=scm, candidate_edges=list(cand),
        ci_cfg={"ci_backend": "linear", "backend_kwargs": {}, "alpha": 0.1,
                "condition_on_self_history": True},
        alpha=0.1, seed=seed)
    # Prefer the method's own p-value where it reports one, rather than a monotone stand-in.
    if per_edge and "p_value" in per_edge[0]:
        vals = {tuple(int(x) for x in r["edge"]): float(r["p_value"]) for r in per_edge}
        return vals, "p-value", list(sel), meta
    vals = {tuple(int(x) for x in r["edge"]): float(r[score_key]) for r in per_edge}
    return vals, "larger-is-stronger", list(sel), meta


def run_score_track_method(name: str, scm, seed: int):
    """Wrap a lagged-score adapter. It sees a BenchmarkInstance, so the truth cannot reach it."""
    from miragebench.bench.schema import BenchmarkInstance
    n_nodes, max_lag = int(scm.data.shape[1]), int(scm.meta["max_lag"])
    inst = BenchmarkInstance(
        record=np.asarray(scm.data, dtype=float), n_nodes=n_nodes, max_lag=max_lag,
        candidate_edges=list(build_candidate_edges(n_nodes, max_lag, contemporaneous=False)),
        metadata={})
    out = SCORE_ADAPTERS[name](inst, {"seed": seed})
    vals = {tuple(int(x) for x in e): float(v) for e, v in out.scores.items()}
    # A score track returns no selected set: manufacturing one would add a calibration step the
    # method does not make.
    return vals, "larger-is-stronger", [], dict(out.meta)


def _score_adapters():
    from miragebench.bench.adapter_var import run_var
    from miragebench.bench.adapter_varlingam import run_varlingam
    from miragebench.bench.adapter_neural_granger_cv import run_neural_granger_cv
    return {"VAR": run_var, "VARLiNGAM": run_varlingam, "Neural Granger": run_neural_granger_cv}


SCORE_ADAPTERS = _score_adapters()
CONFIG_SHA256 = ""
DISPATCH = {n: run_condition_method for n in CONDITIONS}
DISPATCH.update({n: run_score_track_method for n in SCORE_ADAPTERS})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, help="a name from the frozen roster")
    ap.add_argument("--c", type=float, nargs="*", default=list(CANON.C_GRID))
    ap.add_argument("--seeds", type=int, nargs="*", default=list(CANON.SEEDS))
    ap.add_argument("--out", default=None)
    # A rerun writes beside the committed grid, which stays as the control it is compared against.
    ap.add_argument("--stage", default=None,
                    help="directory to write this run's grid and cells into, in place of "
                         "runs_canonical/")
    a = ap.parse_args()
    out_root = Path(a.stage).resolve() if a.stage else OUT
    out_root.mkdir(parents=True, exist_ok=True)

    m = RS.by_name(a.method)                       # raises if it is not in the roster
    if a.method not in DISPATCH:
        raise SystemExit(f"{a.method} has no adapter registered in this script")

    stack = assert_pinned_stack(a.method)
    print(f"[stack] numpy {stack['numpy']}, scipy {stack['scipy']}, "
          f"scikit-learn {stack['scikit-learn']}")
    manifest = {r["cell_id"]: r for r in csv.DictReader(
        (OUT / "canonical_manifest.csv").open())}
    out_path = (Path(a.out).resolve() if a.out
                else out_root / f"pair_{a.method.replace(' ', '_').replace('.', '')}.csv")
    if out_path.parent != out_root:
        raise SystemExit(f"refusing to write outside {out_root}")

    # Rows are appended as produced and a cell already present is skipped, so a grid resumes.
    # The per-method lock stops two queues appending duplicate cells to one file.
    lock = out_path.with_suffix(".lock")
    try:
        lock_fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(lock_fd, f"{os.getpid()}\n".encode())
        os.close(lock_fd)
    except FileExistsError:
        holder = lock.read_text().strip()
        # A lock can outlive a killed holder, so the holder is checked and a dead one's is cleared.
        alive = True
        try:
            os.kill(int(holder), 0)
        except (ValueError, ProcessLookupError):
            alive = False
        except PermissionError:
            alive = True
        if alive:
            print(f"[skip] {a.method} is already being run by pid {holder}; refusing to write the "
                  f"same file from two processes")
            return 0
        print(f"[lock] clearing a stale lock left by pid {holder}, which is no longer running")
        lock.unlink(missing_ok=True)
        lock_fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(lock_fd, f"{os.getpid()}\n".encode())
        os.close(lock_fd)
    atexit.register(lambda: lock.unlink(missing_ok=True))

    done = set()
    if out_path.exists():
        rd = csv.DictReader(out_path.open())
        # Appending under a different column set would silently misalign every later row.
        if list(rd.fieldnames or []) != FIELDS:
            raise SystemExit(
                f"{out_path.name} was written with a different column set, so appending to it "
                f"would misalign every later row. Delete it and re-run, which is what a schema "
                f"change requires.\n  file: {rd.fieldnames}\n  now : {FIELDS}")
        done = {r["cell_id"] for r in rd}
        print(f"[resume] {len(done)} cell(s) already in {out_path.name}, skipping those")
    fh = out_path.open("a" if done else "w", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if not done:
        writer.writeheader()
        fh.flush()

    # Every projected quantity is written per cell, so a later evaluation layer needs no re-run.
    proj_dir = out_root / f"proj_{a.method.replace(' ', '_').replace('.', '')}"
    proj_dir.mkdir(exist_ok=True)

    u_cross = P.cross_node_universe(CANON.N)
    u_self = P.self_pair_universe(CANON.N)
    u_all = u_cross + u_self
    commit = _commit()
    global CONFIG_SHA256
    CONFIG_SHA256 = _config_sha256()
    rows = []
    for c in a.c:
        for seed in a.seeds:
            if CANON.cell_id(c, seed) in done:
                continue
            scm, truth, cid, rec_sha = load_canonical(c, seed, manifest)
            base = {"cell_id": cid, "method": a.method, "c": c, "seed": seed,
                    "record_sha256": rec_sha, "repo_commit": commit}
            t0 = time.time()
            try:
                vals, orient, sel, meta = DISPATCH[a.method](a.method, scm, seed)
                s_cross = P.project_scores(vals, u_cross, orientation=orient)
                s_self = P.project_scores(vals, u_self, orientation=orient)
                s_all = P.project_scores(vals, u_all, orientation=orient)
                t_cross = P.project_truth(truth, CANON.N)
                t_self = P.project_truth(truth, CANON.N, include_self=True) - t_cross
                t_all = P.project_truth(truth, CANON.N, include_self=True)
                # A pair's attributed lags are all those carrying its strongest value, ties kept.
                best_lags = P.lag_maximizers(vals, u_cross, orientation=orient)
                tl = P.lag_truth(truth, CANON.N)
                # Own set where there is one, top N otherwise; the basis is recorded per row
                # because the two denominators differ.
                if sel:
                    recovered = {(int(e[0]), int(e[1])) for e in sel if int(e[0]) != int(e[1])}
                    basis = "own set"
                else:
                    ranked = sorted(u_cross, key=lambda q: -s_cross[q])
                    recovered = set(ranked[:CANON.N])
                    basis = f"top {CANON.N}"
                lag = P.lag_accuracy(best_lags, tl, recovered)

                ec = P.evaluate_pairs(s_cross, t_cross, u_cross, budgets=BUDGETS)
                es = P.evaluate_pairs(s_self, t_self, u_self)
                ea = P.evaluate_pairs(s_all, t_all, u_all)
                row = {**base, "status": "ok", "elapsed_s": round(time.time() - t0, 2),
                             "orientation": orient, "n_scored": len(vals),
                             "aupr_cross": ec["aupr"], "chance_cross": ec["chance"],
                             "prevalence_cross": ec["prevalence"],
                             "n_positive_cross": ec["n_positive"],
                             "aupr_self": es["aupr"], "chance_self": es["chance"],
                             "n_positive_self": es["n_positive"], "aupr_incl_self": ea["aupr"],
                             "precision_at_k_40": ec["precision_at_k_40"],
                             "recall_at_k_40": ec["recall_at_k_40"],
                             "precision_at_k_80": ec["precision_at_k_80"],
                             "recall_at_k_80": ec["recall_at_k_80"],
                       "lag_accuracy": lag["lag_accuracy"],
                       "lag_n_recovered": lag["n_recovered"],
                       "lag_n_tied": lag["n_tied"], "lag_basis": basis,
                       "detail": json.dumps({"n_selected": len(sel), "stack": stack})}
                LR.write_cell(
                    proj_dir / f"{cid}.npz", pairs=u_cross, max_lag=CANON.L, score=s_cross,
                    lag_values={e: v for e, v in vals.items() if int(e[0]) != int(e[1])},
                    maximizers=best_lags,
                    lagged_selected=[tuple(int(x) for x in e) for e in sel if len(e) == 3],
                    evaluated=recovered, truth_pairs=t_cross, orientation=orient,
                    lag_source="per-lag scores",
                    meta={"method": a.method, "cell_id": cid, "record_sha256": rec_sha,
                          "truth_sha256": manifest[cid]["truth_sha256"],
                          "repo_commit": commit, "basis": basis,
                          "config_sha256": CONFIG_SHA256,
                          "adapter_sha256": _adapter_sha256(a.method),
                          "n_selected": len(sel)})
                rows.append(row); writer.writerow(row); fh.flush()
                print(f"  {cid}  aupr={ec['aupr']:.4f} chance={ec['chance']:.4f} "
                      f"({time.time() - t0:.1f}s)", flush=True)
            except Exception as exc:                    # a failure is a row, never a deletion
                row = {**base, "status": "failed", "elapsed_s": round(time.time() - t0, 2),
                       "orientation": "", "n_scored": 0,
                       **{k: "" for k in FIELDS if k.startswith(("aupr", "chance", "prev",
                                                                "n_positive", "precision",
                                                                "recall", "lag_"))},
                       "detail": json.dumps({"error": f"{type(exc).__name__}: {exc}"[:400]})}
                rows.append(row); writer.writerow(row); fh.flush()
                print(f"  {cid}  FAILED  {type(exc).__name__}: {exc}", flush=True)

    fh.close()
    total = list(csv.DictReader(out_path.open()))
    ok = sum(1 for r in total if r["status"] == "ok")
    print(f"[canonical] {a.method}: {ok}/{len(total)} ok in file "
          f"({len(rows)} produced this run) -> {out_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
