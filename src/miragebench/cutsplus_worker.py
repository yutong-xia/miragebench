"""One CUTS+ cell in its own process, launched as a subprocess by ``cutsplus_adapter.run_cell``.

Imports the vendored upstream unmodified, passes ``true_cm=None``, and writes its result by atomic
rename, so a killed worker leaves no partial output.
"""

# The model is CUTS+ (Cheng et al., AAAI 2024): https://github.com/jarrycyx/UNN, subdirectory
# CUTS_Plus/, MIT, vendored unmodified under third_party/cuts_plus/ at a pinned commit. It is
# not our contribution; only this worker is ours.

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = ROOT / "third_party" / "cuts_plus"


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True, help=".npy of the (T, N) observed record")
    ap.add_argument("--opt", required=True, help=".json of the RESOLVED upstream args (no 'auto')")
    ap.add_argument("--out", required=True, help="result .json, written only on success")
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    opt_dict = json.loads(Path(args.opt).read_text())
    # Refuse an unresolved value rather than let upstream's main() fill one in implicitly.
    for k, v in opt_dict.items():
        if v == "auto":
            raise SystemExit(f"worker refuses an unresolved 'auto' for {k!r}")

    sys.path.insert(0, str(THIRD_PARTY))
    import torch
    from omegaconf import OmegaConf
    from cuts_plus import MultiCAD, prepross_data          # vendored, unmodified
    from utils.logger import MyLogger                       # vendored, unmodified

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = bool(opt_dict.pop("_cudnn_deterministic", True))
    torch.backends.cudnn.benchmark = bool(opt_dict.pop("_cudnn_benchmark", False))

    record = np.load(args.record)                            # (T, N)
    data = prepross_data(record[:, :, None])                 # upstream's own preprocessing
    mask = np.ones_like(data)

    opt = OmegaConf.create(opt_dict)
    # Redirection off: MyLogger rebinds sys.stdout when it is on, and the parent needs this stream.
    log = MyLogger(args.log_dir, stderr=False, tensorboard=False, stdout=False)

    t0 = time.time()
    model = MultiCAD(opt, log, device=args.device)
    model.train(data, mask, data, None)                      # true_cm=None: truth is withheld
    elapsed = time.time() - t0

    # P is [cause, effect] and is not transposed: upstream's Graph[m, n] already weights m into n.
    G = model.G.detach().cpu().numpy()
    GT = model.GT.detach().cpu().numpy()
    P = np.asarray(G, dtype=float).dot(_sigmoid(GT))

    peak = (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None
    payload = {
        "status": "ok",
        "elapsed_s": round(elapsed, 2),
        "peak_gpu_mib": None if peak is None else round(peak, 1),
        "scores_shape": list(P.shape),
        "all_finite": bool(np.all(np.isfinite(P))),
        "true_cm_is_none": True,
        "score_granularity": "pair",
        "recovery_eligible": False,
        "seed": args.seed,
        "torch": torch.__version__,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    # The scores land first, so result.json existing implies the scores beside it are complete.
    out = Path(args.out)
    scores_final = out.with_suffix(".scores.npy")
    scores_tmp = out.with_suffix(".scores.npy.tmp.npy")       # np.save appends .npy if absent
    np.save(scores_tmp, P)
    os.replace(scores_tmp, scores_final)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
