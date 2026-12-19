"""Score a worker method's per-cell outputs into the rows every other method produces.

The workers write standardized arrays in their own interpreters; scoring happens once, here, in the
main environment. A failed or timed-out cell becomes a row carrying its reason, never a dropped one."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from miragebench.bench import pair as P
from miragebench.bench import lag_record as LR
from miragebench.bench import roster as RS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_canonical_records as CANON                                    # noqa: E402
import run_canonical_pairs as RUNNER                                      # noqa: E402
from adapter_sources import sources_for                                   # noqa: E402

OUT = ROOT / "runs_canonical"


# Which adapter produced a grid is answered by file hash, not by the commit id at scoring time.


def _callable_sha256(method: str):
    """The sha256 of the method's own adapter source, not of the shared file it lives in."""
    import hashlib
    import inspect
    try:
        sys.path.insert(0, str(ROOT / "scripts" / "worker"))
        import worker as W
        fn = W.METHODS.get(method)
        if fn is None:
            return None
        return hashlib.sha256(inspect.getsource(inspect.unwrap(fn)).encode()).hexdigest()
    except Exception:
        return None


def _adapter_provenance(method: str, commit: str) -> dict:
    import hashlib
    files = {}
    for rel in sources_for(method):
        f = ROOT / rel
        files[rel] = hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else "MISSING"
    try:
        dirty = subprocess.run(["git", "status", "--porcelain", "--"] + list(sources_for(method)),
                               cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        dirty = "unknown"
    return {"method": method, "commit_at_scoring": commit, "adapter_sha256": files,
            "adapter_callable_sha256": _callable_sha256(method),
            "adapter_uncommitted_changes": dirty or None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, help="the roster name, e.g. GVAR")
    ap.add_argument("--cells-dir", required=True, help="where the worker wrote its per-cell files")
    # A rerun writes beside the committed grid, which stays as the control.
    ap.add_argument("--stage", default=None,
                    help="directory to write this scoring's grid and cells into, in place of "
                         "runs_canonical/")
    a = ap.parse_args()
    out_root = Path(a.stage).resolve() if a.stage else OUT
    out_root.mkdir(parents=True, exist_ok=True)

    RS.by_name(a.method)                           # raises if it is not in the roster
    src = Path(a.cells_dir)
    if not src.is_dir():
        raise SystemExit(f"no such directory {src}")
    manifest = {r["cell_id"]: r for r in csv.DictReader((OUT / "canonical_manifest.csv").open())}
    out_path = out_root / f"pair_{a.method.replace(' ', '_').replace('.', '')}.csv"
    proj_dir = out_root / f"proj_{a.method.replace(' ', '_').replace('.', '')}"
    proj_dir.mkdir(exist_ok=True)
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        commit = "unknown"
    prov = _adapter_provenance(a.method, commit)

    u_cross = P.cross_node_universe(CANON.N)
    u_self = P.self_pair_universe(CANON.N)
    u_all = u_cross + u_self
    rows = []
    for c in CANON.C_GRID:
        for seed in CANON.SEEDS:
            cid = CANON.cell_id(c, seed)
            f = src / f"{cid}.npz"
            base = {"cell_id": cid, "method": a.method, "c": c, "seed": seed,
                    "record_sha256": manifest[cid]["record_sha256"], "repo_commit": commit,
                    "orientation": "larger-is-stronger"}
            blank = {k: "" for k in RUNNER.FIELDS
                     if k.startswith(("aupr", "chance", "prev", "n_positive", "precision",
                                      "recall", "lag_"))}
            if not f.exists():
                rows.append({**base, **blank, "status": "not run", "elapsed_s": "", "n_scored": 0,
                             "lag_basis": "", "detail": json.dumps({"reason": "no worker output"})})
                continue
            with np.load(f, allow_pickle=False) as d:
                meta = json.loads(str(d["meta"]))
                score = np.asarray(d["pair_score"], dtype=float)
                lag = np.asarray(d["lag_argmax"], dtype=int)
                sel = np.asarray(d["selected"], dtype=bool)
                # The raw per-(pair, lag) tensor where the worker emits one; its absence is a
                # property of the method, which then contributes its single reported lag.
                lag_scores = (np.asarray(d["lag_scores"], dtype=float)
                              if "lag_scores" in d.files else None)
                lagged_sel = (np.asarray(d["lagged_selected"], dtype=bool)
                              if "lagged_selected" in d.files else None)
            if meta.get("status") != "ok" or score.size == 0:
                rows.append({**base, **blank, "status": meta.get("status", "failed"),
                             "elapsed_s": meta.get("elapsed_s", ""), "n_scored": 0,
                             "lag_basis": "", "detail": json.dumps(meta)})
                continue

            # Truth is regenerated here and checked against the manifest; the worker never saw it.
            import hashlib
            from miragebench.datasets import load_dataset
            scm = load_dataset("semi_synthetic", seed=seed, **CANON.scm_config(c))
            truth = sorted(tuple(int(x) for x in e) for e in scm.true_edges)
            if hashlib.sha256(json.dumps(truth, separators=(",", ":")).encode()).hexdigest() \
                    != manifest[cid]["truth_sha256"]:
                raise SystemExit(f"{cid}: regenerated truth differs from the manifest")

            s_cross = P.project_pair_matrix(score, u_cross)
            s_self = P.project_pair_matrix(score, u_self)
            s_all = P.project_pair_matrix(score, u_all)
            t_cross = P.project_truth(truth, CANON.N)
            t_all = P.project_truth(truth, CANON.N, include_self=True)
            t_self = t_all - t_cross
            ec = P.evaluate_pairs(s_cross, t_cross, u_cross, budgets=RUNNER.BUDGETS)
            es = P.evaluate_pairs(s_self, t_self, u_self)
            ea = P.evaluate_pairs(s_all, t_all, u_all)

            tl = P.lag_truth(truth, CANON.N)
            reported = {(j, i): int(lag[j, i]) for (j, i) in u_cross if lag[j, i] >= 1}
            # A method with no lag axis gets a blank lag cell, not the 0.0 the same arithmetic
            # would return, which would read as placing every lag wrongly rather than as none. The
            # four carriers below declare it; a worker that says nothing is treated as lag-emitting.
            emits_lag = meta.get("emits_lag", not (meta.get("no_lag_index", False)
                                                   or meta.get("lag_collapsed", False)
                                                   or meta.get("score_granularity") == "pair"))
            # With no pair score there is no ranking, so the shared budget is not a fallback: the
            # evaluated set stays empty and the statistic is NA on it.
            no_rank = bool(meta.get("no_pair_score", False))
            if sel.any():
                recovered = {(j, i) for (j, i) in u_cross if sel[j, i]}
                basis = "own set"
            elif no_rank:
                recovered = set()
                basis = "no evaluated set; no pair score"
            else:
                recovered = set(sorted(u_cross, key=lambda q: -s_cross[q])[:CANON.N])
                basis = f"top {CANON.N}"
            # The maximizing set, from the raw per-lag values or from the single reported lag.
            if lag_scores is not None:
                # Restricted to pairs the adapter reported a lag for, so a floor-value tie reads
                # as the abstention it is rather than earning shared credit.
                vals = {(j, i, t + 1): float(lag_scores[j, i, t])
                        for (j, i) in u_cross if (j, i) in reported
                        for t in range(lag_scores.shape[2])
                        if np.isfinite(lag_scores[j, i, t])}
                maximizers = P.lag_maximizers(vals, u_cross, orientation="larger-is-stronger")
                # Known-answer check: the adapter's own argmax must be among these maximizers,
                # and is not if the tensor was reindexed onto the wrong lag order.
                off = [q for q in maximizers if reported[q] not in maximizers[q]]
                if off:
                    raise SystemExit(
                        "%s %s: the raw per-lag tensor disagrees with the adapter's own reported "
                        "lag on %d pair(s), e.g. %s reported %d, maximizers %s. The two are views "
                        "of one fit and cannot disagree; the lag axis is misindexed."
                        % (a.method, cid, len(off), off[0], reported[off[0]],
                           maximizers[off[0]]))
                lag_source = "per-lag scores"
            else:
                vals = {}
                maximizers = {q: (reported[q],) for q in u_cross if q in reported}
                lag_source = "reported lag index"
            la = (P.lag_accuracy(maximizers, tl, recovered) if emits_lag
                  else {"lag_accuracy": "", "n_recovered": "", "n_tied": ""})
            if not emits_lag:
                basis += "; no lag axis"
                maximizers, vals, lag_source = {}, {}, "none"

            if lagged_sel is not None:
                lagged_selected = [(j, i, t + 1) for (j, i) in u_cross
                                   for t in range(lagged_sel.shape[2]) if lagged_sel[j, i, t]]
            else:
                # A pair-level set, recorded at the lag the worker attributes and flagged in the
                # meta, rather than invented across every lag.
                lagged_selected = [(j, i, reported[(j, i)]) for (j, i) in u_cross
                                   if sel[j, i] and (j, i) in reported]
            LR.write_cell(
                proj_dir / f"{cid}.npz", pairs=u_cross, max_lag=CANON.L, score=s_cross,
                lag_values=vals, maximizers=maximizers, lagged_selected=lagged_selected,
                evaluated=recovered, truth_pairs=t_cross,
                orientation="larger-is-stronger", lag_source=lag_source,
                meta={"method": a.method, "cell_id": cid,
                      "record_sha256": manifest[cid]["record_sha256"],
                      "truth_sha256": manifest[cid]["truth_sha256"],
                      "repo_commit": commit, "basis": basis, "emits_lag": bool(emits_lag),
                      # The frozen slice and evaluator settings, hashed, so a cell records the
                      # configuration that produced it and not only the commit.
                      "config_sha256": RUNNER._config_sha256(),
                      "selected_set_is_lagged": lagged_sel is not None,
                      "adapter_callable_sha256": prov.get("adapter_callable_sha256"),
                      "adapter_sha256": prov.get("adapter_sha256"),
                      "worker_meta_status": meta.get("status")})
            rows.append({**base, "status": "ok", "elapsed_s": meta.get("elapsed_s", ""),
                         "n_scored": int(np.isfinite(score).sum()),
                         "aupr_cross": ec["aupr"], "chance_cross": ec["chance"],
                         "prevalence_cross": ec["prevalence"],
                         "n_positive_cross": ec["n_positive"], "aupr_self": es["aupr"],
                         "chance_self": es["chance"], "n_positive_self": es["n_positive"],
                         "aupr_incl_self": ea["aupr"],
                         "precision_at_k_40": ec["precision_at_k_40"],
                         "recall_at_k_40": ec["recall_at_k_40"],
                         "precision_at_k_80": ec["precision_at_k_80"],
                         "recall_at_k_80": ec["recall_at_k_80"],
                         "lag_accuracy": la["lag_accuracy"], "lag_n_recovered": la["n_recovered"],
                         "lag_n_tied": la.get("n_tied", ""), "lag_basis": basis,
                         "detail": json.dumps({"n_selected": int(sel.sum()), **{
                             k: v for k, v in meta.items() if k not in ("status", "elapsed_s")}})})

    (out_root / ("PROVENANCE_%s.json" % a.method.replace(" ", "_").replace("+", "plus"))).write_text(
        json.dumps(prov, indent=2, sort_keys=True) + "\n")
    with out_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=RUNNER.FIELDS); w.writeheader(); w.writerows(rows)
    import collections
    kinds = collections.Counter(r["status"] for r in rows)
    print(f"[score] {a.method}: {len(rows)} cells -> {out_path.name}, statuses {dict(kinds)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
