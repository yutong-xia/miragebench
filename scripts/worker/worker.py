"""Run one method on the canonical records, in whatever interpreter that method needs.

Imports nothing from the evaluator and never loads ground truth: it reads a canonical record,
calls the method's own code, and writes a standardized array that is scored later, once, in the
main environment.
"""
# Per cell, [j, i] scores j -> i and every value is larger-is-stronger:
#   pair_score      (N, N)     float  pair strength
#   lag_argmax      (N, N)     int    attributed lag, 0 where the method attributes none
#   selected        (N, N)     bool   the method's own set, empty where it has none
#   lag_scores      (N, N, L)  float  raw value at [j, i, tau - 1]; NaN or absent where none
#   lagged_selected (N, N, L)  bool   lag-resolution set; absent if its own set is pair-level
#   meta            json       versions, elapsed time, what the method reported
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
CODE = HERE.parents[2]
VENDOR = Path(os.environ.get("MIRAGEBENCH_VENDOR_DIR", CODE / "vendor")).resolve()
CANON_DIR = CODE / "data" / "canonical_records"


# Optional upstreams are cloned externally, never redistributed here; see README.md.
# None of them is our contribution; only the adapters here are ours.
UPSTREAMS = {
    "TCDF": ("TCDF", "https://github.com/M-Nauta/TCDF", "8242232"),
    "NTS-NOTEARS": ("NTS-NOTEARS", "https://github.com/xiangyu-sun-789/NTS-NOTEARS", "e1ba34b"),
    "GVAR": ("GVAR", "https://github.com/i6092467/GVAR", "e06268f"),
    "CUTS": ("CUTS_repo/CUTS", "https://github.com/jarrycyx/UNN", "2212724"),
    "TSCI": ("tangentspaces/python", "https://github.com/KurtButler/tangentspaces", "fc7b71f"),
    "JRNGC": ("JRNGC", "https://github.com/ElleZWQ/JRNGC", "2c39117"),
}

# Released packages, installed and called as published, never redistributed here: causalnex
# (Apache-2.0, https://github.com/mckinsey/causalnex) for DYNOTEARS, causationentropy (MIT,
# https://github.com/Center-For-Complex-Systems-Science/causationentropy) for oCSE, fpcmci and
# IDTxl (both GPL-3.0) for F-PCMCI, tigramite (GPL-3.0, https://github.com/jakobrunge/tigramite)
# for its validator, and torch (BSD-3-Clause, https://github.com/pytorch/pytorch).
PACKAGE_REQUIREMENTS = {
    "DYNOTEARS": ("causalnex",),
    "GVAR": ("torch",),
    "NTS-NOTEARS": ("torch",),
    "TCDF": ("torch", "pandas"),
    "CUTS+": ("torch", "omegaconf", "tqdm"),
    "oCSE": ("causationentropy",),
    "CUTS": ("torch", "omegaconf"),
    "F-PCMCI": ("fpcmci", "idtxl", "tigramite", "jpype"),
    "Neural Granger (cLSTM)": ("torch",),
    "JRNGC": ("torch",),
}


def _refuse(method: str, detail: str) -> "SystemExit":
    return SystemExit(
        f"{method} is supported by a shipped MirageBench adapter, but its optional upstream "
        f"environment is incomplete: {detail}. No substitute method was run.")


def preflight(method: str) -> None:
    """Fail before loading a record when an optional upstream or package is unavailable."""
    if method in UPSTREAMS:
        relative, url, commit = UPSTREAMS[method]
        path = VENDOR / relative
        if not path.is_dir():
            raise _refuse(method, f"clone {url} at {commit} into {path}")
    missing = [name for name in PACKAGE_REQUIREMENTS.get(method, ())
               if importlib.util.find_spec(name) is None]
    if missing:
        raise _refuse(method, f"missing Python package(s) {', '.join(missing)}")
    if method == "CUTS+":
        required = (CODE / "third_party" / "cuts_plus",
                    CODE / "configs" / "cutsplus.yaml")
        missing_paths = [str(path) for path in required if not path.exists()]
        if missing_paths:
            raise _refuse(method, "missing " + ", ".join(missing_paths))
    if method == "Neural Granger (cLSTM)" and not (
            CODE / "third_party" / "neural_gc" / "models" / "clstm.py").is_file():
        raise _refuse(method, "missing required local third_party/neural_gc/models/clstm.py")
    if method == "TiMINo":
        if not (VENDOR / "codeTimino" / "timino_causality.R").is_file():
            raise _refuse(method, f"unpack the pinned TiMINo source into {VENDOR / 'codeTimino'}")
        if not (HERE.parent / "timino_run.R").is_file():
            raise _refuse(method, "missing shipped scripts/worker/timino_run.R")
        rscript = os.environ.get("MIRAGE_TIMINO_RSCRIPT") or shutil.which("Rscript")
        if not rscript or not Path(rscript).is_file():
            raise _refuse(method, "Rscript was not found; activate the TiMINo R environment or "
                          "set MIRAGE_TIMINO_RSCRIPT")
    if method == "F-PCMCI" and shutil.which("java") is None:
        raise _refuse(method, "a Java runtime was not found on PATH")


def run_dynotears(X: np.ndarray, max_lag: int, seed: int) -> dict:
    """CausalNex's official DYNOTEARS. Weights are the pair score; its own threshold is its set."""
    from causalnex.structure.dynotears import from_numpy_dynamic
    n = X.shape[1]
    # Standardized: at the published penalties an unscaled series returns an empty graph.
    Z = (X - X.mean(axis=0)) / np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
    lagged = np.column_stack([np.roll(Z, k, axis=0) for k in range(1, max_lag + 1)])[max_lag:]
    sm = from_numpy_dynamic(Z[max_lag:], lagged, lambda_w=0.1, lambda_a=0.1, w_threshold=0.0)
    w = np.zeros((max_lag, n, n))
    for u, v, d in sm.edges(data=True):
        # CausalNex names nodes "<index>_lag<k>"; only inter-slice edges carry a lag.
        su, ku = u.rsplit("_lag", 1) if "_lag" in u else (u, "0")
        sv, kv = v.rsplit("_lag", 1) if "_lag" in v else (v, "0")
        ku, kv = int(ku), int(kv)
        if ku >= 1 and kv == 0:
            w[ku - 1, int(su), int(sv)] = abs(float(d.get("weight", 0.0)))
    score = w.max(axis=0)
    lag_scores = np.transpose(w, (1, 2, 0))
    return {"pair_score": score, "lag_argmax": (w.argmax(axis=0) + 1) * (score > 0),
            "selected": score > 0.01, "lag_scores": lag_scores,
            "lagged_selected": lag_scores > 0.01,
            "meta": {"w_threshold_for_set": 0.01, "lag_axis": "named by CausalNex's own suffix"}}


def run_gvar(X: np.ndarray, max_lag: int, seed: int) -> dict:
    """GVAR with time-reversed Granger causality choosing its own sparsity level."""
    sys.path.insert(0, str(VENDOR / "GVAR"))
    import torch
    from training import training_procedure_trgc
    Z = (X - X.mean(0)) / X.std(0)                 # the repository standardizes every column
    a_hat, strengths, coeffs = training_procedure_trgc(
        data=Z, order=max_lag, hidden_layer_size=50, end_epoch=1000, batch_size=64,
        lmbd=0.2, gamma=0.5, seed=seed, num_hidden_layers=2, initial_learning_rate=1e-4,
        Q=20, use_cuda=torch.cuda.is_available(), verbose=False, display=False)[:3]
    # Transposed: GVAR's estimate is [effect, cause]; training.py, training_procedure_trgc.
    s = np.abs(np.asarray(strengths, dtype=float)).T
    # The coefficient tensor is (time, order, effect, cause), so the time axis is reduced first.
    # Lag axis is oldest-first: index k is lag (order - k). utils.py, construct_training_dataset.
    c = np.abs(np.asarray(coeffs, dtype=float))
    if c.ndim == 4:
        c = np.median(c, axis=0)
    lag = (max_lag - c.argmax(axis=0)).T if c.ndim == 3 else np.zeros_like(s, dtype=int)
    if c.ndim == 3:
        lag_scores = np.stack([c[max_lag - tau].T for tau in range(1, max_lag + 1)], axis=2)
    else:
        lag_scores = None
    out = {"pair_score": s, "lag_argmax": lag.astype(int),
           "selected": np.asarray(a_hat, dtype=bool).T,
           "meta": {"selection": "TRGC", "orientation": "transposed to [cause, effect]",
                    "lag_axis": "oldest-first: index k is lag (order - k)"}}
    if lag_scores is not None:
        out["lag_scores"] = lag_scores
    return out


def run_nts_notears(X: np.ndarray, max_lag: int, seed: int) -> dict:
    """NTS-NOTEARS. The adapter reads the adjacency the model exposes, not the entry point's files."""
    # Its modules import each other flatly, so the package directory itself goes on the path.
    sys.path.insert(0, str(VENDOR / "NTS-NOTEARS"))
    sys.path.insert(0, str(VENDOR / "NTS-NOTEARS" / "notears"))
    import torch
    from notears.nts_notears import NTS_NOTEARS, train_NTS_NOTEARS
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.double)
    n = X.shape[1]
    Z = (X - X.mean(0)) / X.std(0)
    names = [str(k) for k in range(n)]
    model = NTS_NOTEARS(dims=[n, 10, 1], bias=True, number_of_lags=max_lag,
                        variable_names_no_time=names, prior_knowledge=None)
    train_NTS_NOTEARS(model, Z, device="cpu", lambda1=0.002, lambda2=0.005,
                      w_threshold=0.0, h_tol=1e-8, verbose=0, rho_max=1e16)
    with torch.no_grad():
        _, w_nar = model.fc1_to_adj()
    w = np.abs(np.asarray(w_nar, dtype=float))     # documented row -> column
    if w.ndim == 2:                                 # lags stacked along the source axis
        w = w.reshape(max_lag, n, n)
    score = w.max(axis=0)
    # Lag axis is oldest-first: block b is lag (max_lag - b). Upstream nts_notears.py, fc1_to_adj.
    lag_scores = np.stack([w[max_lag - tau] for tau in range(1, max_lag + 1)], axis=2)
    return {"pair_score": score, "lag_argmax": (max_lag - w.argmax(axis=0)) * (score > 0),
            "selected": score > 0.3, "lag_scores": lag_scores,
            "lagged_selected": lag_scores > 0.3,
            "meta": {"w_threshold_for_set": 0.3,
                     "lag_axis": "oldest-first: block b is lag (max_lag - b)"}}



def run_neural_granger_clstm(X: np.ndarray, max_lag: int, seed: int) -> dict:
    """Neural Granger, cLSTM variant. Pair-only: a summary graph with no lag index."""
    # The typed adapter is src/miragebench/bench/adapter_neural_granger_clstm.py.
    # max_lag is not forwarded: `context` is a backpropagation length, not a lag order.
    # Upstream's `GC(threshold=True)` is a zero test, not a selection rule, so `selected` is empty.
    from miragebench.bench.adapter_neural_granger_clstm import run_neural_granger_clstm as _A
    from miragebench.bench.schema import BenchmarkInstance
    n = X.shape[1]
    out = _A(BenchmarkInstance(record=np.asarray(X, dtype=float), n_nodes=n, max_lag=max_lag,
                               candidate_edges=[], metadata={}), {"seed": seed})
    return {"pair_score": np.asarray(out.scores, dtype=float),
            "lag_argmax": np.zeros((n, n), dtype=int),
            "selected": np.zeros((n, n), dtype=bool),
            "meta": dict(out.meta)}

# Verbatim from JRNGC's own F_var.yaml, the default --yaml_dir paired with --data_type var.
JRNGC_VAR_YAML = {"jacobian_lam": 0.01, "struct_loss_choice": "JF", "hidden": 50, "layers": 0,
                  "dropout": 0.2, "lr": 1e-3, "max_iter": 10000, "JFn": 1}


def run_jrngc(X: np.ndarray, max_lag: int, seed: int) -> dict:
    """JRNGC. One shared prediction model for every target, read by its input-output Jacobian."""
    # The repository root itself: tgc/model/jrngc.py imports a top-level `model_params`.
    sys.path.insert(0, str(VENDOR / "JRNGC"))
    import torch
    from tgc.model import JRNGC
    n = X.shape[1]
    cfg = JRNGC_VAR_YAML
    # Standardized per variable, then transposed to the [d, t] upstream's VAR generator returns.
    sd = X.std(0)
    Z = np.ascontiguousarray(((X - X.mean(0)) / np.where(sd == 0, 1.0, sd)).T)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # Keyword-only through upstream's `model_decorator`; its VAR generator passes x twice, as here.
    model = JRNGC.from_train(
        d=n, lag=max_lag, layers=cfg["layers"], hidden=cfg["hidden"], dropout=cfg["dropout"],
        jacobian_lam=cfg["jacobian_lam"], struct_loss_choice=cfg["struct_loss_choice"],
        JFn=cfg["JFn"], x=Z, x_eval=Z, lr=cfg["lr"], seed=seed, device=dev,
        max_iter=cfg["max_iter"], verbose=False)[0]
    # Probe pinned to CPU: `jacobian_causal` allocates with no device and assigns `x.grad` into it.
    model = model.to("cpu").eval()
    xt = torch.tensor(Z, dtype=torch.float32).unsqueeze(0)
    xt = xt.transpose(1, 2).unfold(1, max_lag, 1)
    xt = xt.reshape(xt.shape[0] * xt.shape[1], xt.shape[2], xt.shape[3])
    a = np.abs(np.asarray(model.jacobian_causal(xt).detach().cpu().numpy(), dtype=float))
    # `a` is [effect, cause, lag]: `jacobian_causal` writes `jac[:, j]` for `y = self(x)[:, j]`.
    # The diagonal is masked here because upstream's own convention for it differs by generator.
    idx = np.arange(n)
    a[idx, idx, :] = 0.0
    score = a.max(axis=2).T                      # -> the benchmark's [cause, effect]
    # Lag axis is oldest-first: index b is lag (max_lag - b); upstream `exper_loss` predicts
    # `x[:, :, -1]` from `x[:, :, :-1]`, and `get_gc_metrics` front-pads the same way.
    lag = (max_lag - a.argmax(axis=2)).T * (score > 0)
    lag_scores = np.stack([a[:, :, max_lag - tau].T for tau in range(1, max_lag + 1)], axis=2)
    # No native set: upstream publishes no threshold, so the scorer falls back to the shared budget.
    return {"pair_score": score, "lag_argmax": lag.astype(int),
            "selected": np.zeros((n, n), dtype=bool),
            "lag_scores": lag_scores,
            "meta": {"jacobian_lam": cfg["jacobian_lam"],
                     "struct_loss_choice": cfg["struct_loss_choice"],
                     "config_source": "vendor/JRNGC/F_var.yaml (release default --yaml_dir)",
                     "standardized": "per variable, upstream var_stable convention",
                     "train_device": dev, "probe_device": "cpu",
                     "selection": "none native; benchmark common budget"}}

# TCDF's user-facing hidden_layers; its own entry point sets levels = hidden_layers + 1.
TCDF_HIDDEN_LAYERS = 0


def run_tcdf(X: np.ndarray, max_lag: int, seed: int) -> dict:
    """TCDF. One attention model per target; the attention vector is the native pair score."""
    import tempfile
    import pandas as pd
    sys.path.insert(0, str(VENDOR / "TCDF"))
    import TCDF
    n = X.shape[1]
    score = np.zeros((n, n))
    lag = np.zeros((n, n), dtype=int)
    sel = np.zeros((n, n), dtype=bool)
    with tempfile.TemporaryDirectory() as td:
        f = str(Path(td) / "record.csv")
        pd.DataFrame(X, columns=[str(k) for k in range(n)]).to_csv(f, index=False)
        for i in range(n):
            # `layers` is the model depth: levels = hidden_layers + 1, as TCDF's entry point does.
            causes, delays, _loss, scores = TCDF.findcauses(
                str(i), cuda=False, epochs=1000, kernel_size=4,
                layers=TCDF_HIDDEN_LAYERS + 1, log_interval=10 ** 9,
                lr=0.01, optimizername="Adam", seed=seed, dilation_c=4, significance=0.8, file=f)
            v = np.asarray(scores).reshape(-1)[:n]
            score[:, i] = v
            for j in causes:
                sel[int(j), i] = True
            for (tgt, src), d in delays.items():
                if int(tgt) == i:
                    lag[int(src), i] = int(d)
    return {"pair_score": score, "lag_argmax": lag, "selected": sel,
            "meta": {"native_rule": "PIVM validation at significance 0.8"}}


def run_cutsplus(X: np.ndarray, max_lag: int, seed: int) -> dict:
    """CUTS+ through its own approved, hash-pinned configuration and its own subprocess runner."""
    import tempfile
    from miragebench.cutsplus_adapter import (APPROVED_CONFIG_SHA256, load_approved_config,
                                              run_cell)
    cfg, _prov = load_approved_config(CODE / "configs" / "cutsplus.yaml",
                                      require_sha=APPROVED_CONFIG_SHA256)
    with tempfile.TemporaryDirectory() as td:
        r = run_cell(X, cfg=cfg, seed=seed, work_dir=td,
                     device="cuda" if _cuda() else "cpu")
        if r.get("status") != "ok":
            raise RuntimeError(f"CUTS+ returned status {r.get('status')}: {str(r)[:200]}")
        # The matrix the subprocess wrote; recomputing it would be a second implementation.
        sp = Path(td) / "result.scores.npy"
        if not sp.exists():
            raise RuntimeError("CUTS+ reported ok but wrote no score matrix")
        score = np.asarray(np.load(sp), dtype=float)
    n = score.shape[0]
    return {"pair_score": score, "lag_argmax": np.zeros((n, n), dtype=int),
            "selected": np.zeros((n, n), dtype=bool),
            "meta": {"config_sha256": APPROVED_CONFIG_SHA256[:12], "no_lag_index": True}}


def run_ocse(X: np.ndarray, max_lag: int, seed: int) -> dict:
    """oCSE, in its own interpreter; see adapters_ocse."""
    sys.path.insert(0, str(HERE.parent))
    from adapters_ocse import run_ocse as _run_ocse
    return _run_ocse(X, max_lag, seed)


# CUTS's window length; the adapter refuses a record whose max_lag exceeds it.
CUTS_INPUT_STEP = 2


def run_cuts(X: np.ndarray, max_lag: int, seed: int) -> dict:
    """CUTS through its own frozen configuration and its own subprocess, in its own interpreter."""
    # Upstream returns (N, N, input_step) as [effect, cause, lag]; the subprocess transposes it.
    # CUTS exposes no nominal level, so its selected set is empty by construction.
    import subprocess
    import tempfile

    if int(max_lag) > CUTS_INPUT_STEP:
        raise RuntimeError(f"record carries max_lag={max_lag} but the frozen input_step is "
                           f"{CUTS_INPUT_STEP}; the frozen value is not adjustable")
    worker = CODE / "src" / "miragebench" / "cuts_worker.py"
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        rec = td / "record.npy"
        out = td / "result.json"
        np.save(rec, np.asarray(X, dtype=float))
        cmd = [sys.executable, str(worker), "--record", str(rec), "--out", str(out),
               "--log-dir", str(td / "upstream_log"), "--seed", str(int(seed)),
               "--device", "cuda" if _cuda() else "cpu"]
        child_env = os.environ.copy()
        child_env["MIRAGEBENCH_VENDOR_DIR"] = str(VENDOR)
        # start_new_session: the child's own process group, so a kill reaches every descendant.
        proc = subprocess.Popen(cmd, start_new_session=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, env=child_env)
        stdout, _ = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"CUTS worker exited {proc.returncode}: {(stdout or '')[-600:]}")
        if not out.exists():
            raise RuntimeError("CUTS worker exited 0 but wrote no result")
        meta = json.loads(out.read_text())
        # The arrays the subprocess wrote; recomputing them would be a second implementation.
        ap = out.with_suffix(".arrays.npz")
        if not ap.exists():
            raise RuntimeError("CUTS reported ok but wrote no arrays")
        with np.load(ap) as d:
            pair_score = np.asarray(d["pair_score"], dtype=float)
            lag_argmax = np.asarray(d["lag_argmax"], dtype=int)
            selected = np.asarray(d["selected"], dtype=bool)
            # Already on the benchmark's lag order, carried through rather than recomputed.
            lag_scores = (np.asarray(d["lag_scores"], dtype=float)
                          if "lag_scores" in d.files else None)
    out = {"pair_score": pair_score, "lag_argmax": lag_argmax, "selected": selected, "meta": meta}
    if lag_scores is not None:
        out["lag_scores"] = lag_scores
    return out


def run_timino(X: np.ndarray, max_lag: int, seed: int) -> dict:
    """TiMINo, in its own R environment and process; see adapters_timino."""
    sys.path.insert(0, str(HERE.parent))
    from adapters_timino import run_timino as _run
    return _run(X, max_lag, seed)


def run_fpcmci(X: np.ndarray, max_lag: int, seed: int) -> dict:
    """F-PCMCI, in its own interpreter: it needs a JVM, JPype and IDTxl. See adapters_fpcmci."""
    sys.path.insert(0, str(HERE.parent))
    from adapters_fpcmci import run_fpcmci as _run
    return _run(X, max_lag, seed)


def _cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def run_tsci(X: np.ndarray, max_lag: int, seed: int) -> dict:
    """TSCI, the bivariate tangent-space method, over the ordered pairs; see adapters_tsci."""
    sys.path.insert(0, str(HERE.parent))
    from adapters_tsci import run_tsci as _run
    return _run(X, max_lag, seed)


METHODS = {"DYNOTEARS": run_dynotears, "GVAR": run_gvar,
           "NTS-NOTEARS": run_nts_notears, "TCDF": run_tcdf,
           "CUTS+": run_cutsplus, "oCSE": run_ocse, "CUTS": run_cuts,
           "TiMINo": run_timino, "TSCI": run_tsci, "F-PCMCI": run_fpcmci,
           "Neural Granger (cLSTM)": run_neural_granger_clstm, "JRNGC": run_jrngc}


def _atomic_savez(dst, **arrays):
    """Write through a `mkstemp` file in the destination directory, then `os.replace`: atomic
    within the one filesystem, so a reader never sees a partially written cell.
    """
    fd, tmp = tempfile.mkstemp(dir=str(dst.parent), prefix=dst.stem + ".tmp-", suffix=".npz")
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(fh, **arrays)
        os.replace(tmp, dst)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


_MANIFEST_CACHE = {}


def _verify_record(cid, X, true_edges):
    """Refuse a record whose bytes are not the ones in the manifest: both the record and the
    true-edge set are hashed and compared against it, on every cell.
    """
    import csv
    import hashlib
    if not _MANIFEST_CACHE:
        man = CODE / "runs_canonical" / "canonical_manifest.csv"
        if not man.exists():
            raise SystemExit("no canonical manifest at %s; refusing to run unverified" % man)
        with man.open() as fh:
            for row in csv.DictReader(fh):
                _MANIFEST_CACHE[row["cell_id"]] = (row["record_sha256"], row["truth_sha256"])
    want = _MANIFEST_CACHE.get(cid)
    if want is None:
        raise SystemExit("%s is absent from the canonical manifest; refusing to run it" % cid)
    rec = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    got_r = hashlib.sha256(rec.tobytes()).hexdigest()
    truth = sorted(tuple(int(v) for v in e) for e in true_edges)
    got_t = hashlib.sha256(json.dumps(truth, separators=(",", ":")).encode()).hexdigest()
    if got_r != want[0] or got_t != want[1]:
        which = "record" if got_r != want[0] else "truth"
        raise SystemExit(
            "%s: the %s on disk does not match the committed manifest (%s vs %s). The records are "
            "not the ones the rest of the roster used; restore them and re-run rather than scoring "
            "these." % (cid, which, (got_r if which == "record" else got_t)[:12], want[0][:12]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=sorted(METHODS))
    ap.add_argument("--cells", nargs="+", help="canonical cell ids")
    ap.add_argument("--all-cells", action="store_true",
                    help="run the whole canonical slice this worker environment covers")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap-seconds", type=float, default=None)
    a = ap.parse_args()

    if not (a.cells or a.all_cells):
        raise SystemExit("give --cells or --all-cells")
    cells = a.cells
    if a.all_cells:
        sys.path.insert(0, str(CODE / "scripts"))
        import make_canonical_records as C
        cells = [C.cell_id(c, s) for c in C.C_GRID for s in C.SEEDS]
    preflight(a.method)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fn = METHODS[a.method]
    for cid in cells:
        dst = out / f"{cid}.npz"
        if dst.exists():
            print(f"  {cid}  already present, skipped"); continue
        d = np.load(CANON_DIR / f"{cid}.npz")
        X = np.asarray(d["record"], dtype=float)
        _verify_record(cid, X, d["true_edges"])
        max_lag = int(json.loads(str(d["meta"]))["max_lag"])
        seed = int(json.loads(str(d["meta"]))["seed"])
        t0 = time.time()
        try:
            r = fn(X, max_lag, seed)
            el = time.time() - t0
            status = "ok"
            if a.cap_seconds and el > a.cap_seconds:
                status = "timeout"          # recorded, kept, and visible; never silently dropped
            extra = {}
            if r.get("lag_scores") is not None:
                extra["lag_scores"] = np.asarray(r["lag_scores"], float)
            if r.get("lagged_selected") is not None:
                extra["lagged_selected"] = np.asarray(r["lagged_selected"], bool)
            _atomic_savez(
                dst, pair_score=np.asarray(r["pair_score"], float),
                lag_argmax=np.asarray(r["lag_argmax"], int),
                selected=np.asarray(r["selected"], bool), **extra,
                meta=json.dumps({**r.get("meta", {}), "status": status, "elapsed_s": round(el, 2),
                                 "emits_raw_lag_scores": "lag_scores" in extra,
                                 "method": a.method, "python": platform.python_version(),
                                 "numpy": np.__version__}))
            print(f"  {cid}  {status}  {el:.1f}s")
        except Exception as exc:
            _atomic_savez(dst, pair_score=np.zeros((0, 0)), lag_argmax=np.zeros((0, 0), int),
                          selected=np.zeros((0, 0), bool),
                          meta=json.dumps({"status": "failed", "method": a.method,
                                                 "error": f"{type(exc).__name__}: {exc}"[:400],
                                           "elapsed_s": round(time.time() - t0, 2)}))
            print(f"  {cid}  FAILED  {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
