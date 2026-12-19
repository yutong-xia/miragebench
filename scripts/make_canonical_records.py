"""Generate the canonical record set once, hash it, and verify it against the committed manifest.

Every method in the frozen roster reads these files, so a benchmark spanning several isolated
environments checks a hash rather than assuming each runner re-derives the same instance."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from miragebench.datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "data" / "canonical_records"
MANIFEST = ROOT / "runs_canonical" / "canonical_manifest.csv"

# The frozen slice.
N, H, T, L = 40, 1, 600, 2
C_GRID = (0.0, 0.5, 1.0, 2.0)
SEEDS = tuple(range(30))

# Copied verbatim from configs/csweep_boundary.yaml, so a canonical cell matches the
# reported runs exactly.
BASE = dict(max_lag=L, n_timesteps=T, edge_density=0.01, spatial_neighbor_radius=0.30,
            spatial_edge_bonus=0.10, coef_low=0.25, coef_high=0.45, noise_std=1.0,
            spectral_cap=0.90, burn_in=300, alignment="misaligned", dgp="linear", coef_clip=0.5,
            group_size=200, latent_rho=0.5, confounder_loading_low=0.3,
            confounder_loading_high=0.6)


def scm_config(c: float) -> dict:
    return dict(BASE, n_nodes=N, n_latent=H, confounding_strength=float(c))


def cell_id(c: float, seed: int) -> str:
    return f"canon_N{N}_H{H}_c{str(c).replace('.', 'p')}_seed{seed}"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true",
                    help="check every record FILE against the committed manifest, without writing. "
                         "This is the check an isolated environment runs before it is allowed to "
                         "contribute a result. It hashes the files rather than regenerating them, "
                         "because regeneration is exact within one machine and is not across "
                         "machines: the same code on the same package versions produced records "
                         "agreeing to eight decimal places and differing in their last bits.")
    ap.add_argument("--verify-regenerated", action="store_true",
                    help="the stricter, machine-local form: regenerate every record and compare. "
                         "Use it to check that THIS machine still produces what it produced "
                         "before, not to check that another machine agrees with it.")
    a = ap.parse_args()

    verify_files = a.verify and not a.verify_regenerated
    if (a.verify or a.verify_regenerated) and not MANIFEST.exists():
        print(f"no manifest at {MANIFEST.relative_to(ROOT)}; nothing to verify against")
        return 1
    expected = {r["cell_id"]: r for r in csv.DictReader(MANIFEST.open())} if MANIFEST.exists() else {}

    if verify_files:
        rows, mismatches = [], []
        for cid, e in expected.items():
            path = OUT / f"{cid}.npz"
            if not path.exists():
                mismatches.append(f"{cid}: no record file")
                continue
            with np.load(path) as d:
                rec = np.ascontiguousarray(np.asarray(d["record"], dtype=np.float64))
                truth = sorted(tuple(int(x) for x in t) for t in d["true_edges"])
            ok_r = _sha(rec.tobytes()) == e["record_sha256"]
            ok_t = _sha(json.dumps(truth, separators=(",", ":")).encode()) == e["truth_sha256"]
            if not (ok_r and ok_t):
                mismatches.append(f"{cid}: {'record' if not ok_r else 'truth'} hash differs")
            rows.append(cid)
        if mismatches:
            for m in mismatches[:10]:
                print(f"  MISMATCH  {m}")
            print(f"[verify] FAILED: {len(mismatches)} of {len(expected)} record files differ "
                  f"from the manifest")
            return 1
        print(f"[verify] {len(rows)} record files match the committed manifest exactly")
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    rows, mismatches = [], []
    for c in C_GRID:
        for seed in SEEDS:
            cid = cell_id(c, seed)
            scm = load_dataset("semi_synthetic", seed=seed, **scm_config(c))
            rec = np.ascontiguousarray(np.asarray(scm.data, dtype=np.float64))
            truth = sorted(tuple(int(x) for x in e) for e in scm.true_edges)
            if rec.shape != (T, N):
                raise SystemExit(f"{cid}: record is {rec.shape}, expected {(T, N)}")
            if not np.isfinite(rec).all():
                raise SystemExit(f"{cid}: record carries non-finite values")
            rec_sha = _sha(rec.tobytes())
            truth_sha = _sha(json.dumps(truth, separators=(",", ":")).encode())
            row = {"cell_id": cid, "N": N, "H": H, "T": T, "max_lag": L, "c": c, "seed": seed,
                   "n_true_edges": len(truth), "record_sha256": rec_sha,
                   "truth_sha256": truth_sha}
            if a.verify_regenerated:
                e = expected.get(cid)
                if e is None:
                    mismatches.append(f"{cid}: absent from the manifest")
                elif e["record_sha256"] != rec_sha or e["truth_sha256"] != truth_sha:
                    mismatches.append(f"{cid}: hash differs from the manifest")
            else:
                np.savez_compressed(OUT / f"{cid}.npz", record=rec,
                                    true_edges=np.asarray(truth, dtype=np.int64),
                                    meta=json.dumps(row))
            rows.append(row)

    if a.verify_regenerated:
        if mismatches:
            for m in mismatches[:10]:
                print(f"  MISMATCH  {m}")
            print(f"[verify] FAILED: {len(mismatches)} of {len(rows)} records differ")
            return 1
        print(f"[verify] {len(rows)} records REGENERATE to the committed manifest exactly on "
              f"this machine")
        return 0

    with MANIFEST.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    n_edges = sorted({r["n_true_edges"] for r in rows})
    print(f"[canonical] wrote {len(rows)} records to {OUT.relative_to(ROOT)}")
    print(f"[canonical] manifest -> {MANIFEST.relative_to(ROOT)}")
    print(f"[canonical] true lagged edges per record: {n_edges[0]}-{n_edges[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
