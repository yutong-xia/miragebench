"""One CUTS cell in its own process, launched as a subprocess by ``scripts/worker/worker.py``.

Converts a benchmark record into the upstream layout, seeds the run, fixes the score object and
its orientation, and withholds truth by passing ``true_cm=None``."""

# The model is CUTS (Cheng et al., ICLR 2023): https://github.com/jarrycyx/UNN, subdirectory
# CUTS/, MIT, at commit 2212724, resolved from an external checkout and used unmodified. It is
# not our contribution; only this worker is ours.

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VENDOR_ROOT = Path(os.environ.get("MIRAGEBENCH_VENDOR_DIR", ROOT / "vendor")).resolve()
VENDOR = VENDOR_ROOT / "CUTS_repo" / "CUTS"

UPSTREAM_COMMIT = "2212724cce8a7752db564089a7537fecedb0e36d"

# Upstream's own defaults from CUTS/cuts_example.yaml except the three marked [ours]; n_nodes is
# the one value taken from the record.
FROZEN_INPUT_STEP = 2          # [ours] upstream uses 1, which cannot span the generator's max_lag=2
FROZEN_BATCH_SIZE = 128        # [ours] must be <= T - input_step; upstream's 512 gives one batch
FROZEN_TOTAL_EPOCH = 100       # upstream default
FROZEN_SHOW_GRAPH_EVERY = FROZEN_TOTAL_EPOCH + 1   # [ours] logging only: suppresses figure writing

FROZEN_CUTS_ARGS = {
    "input_step": FROZEN_INPUT_STEP,
    "batch_size": FROZEN_BATCH_SIZE,
    "data_dim": 1,
    "total_epoch": FROZEN_TOTAL_EPOCH,
    "supervision_policy": "masked_before_50",
    "fill_policy": "rate_0.1_after_10",
    "show_graph_every": FROZEN_SHOW_GRAPH_EVERY,
    "data_pred": {
        "model": "multi_mlp",
        "pred_step": 1,
        "mlp_hid": 128,
        "mlp_layers": 3,
        "lr_data_start": 1e-4,
        "lr_data_end": 1e-5,
        "weight_decay": 0.001,
        "prob": True,
    },
    "graph_discov": {
        "lambda_s_start": 0.1,
        "lambda_s_end": 0.1,
        "lr_graph_start": 1e-2,
        "lr_graph_end": 1e-3,
        "start_tau": 1,
        "end_tau": 0.1,
        "dynamic_sampling_milestones": [0],
        "dynamic_sampling_periods": [1],
    },
    # Feeds only the plotting branch and the logging AUC, both inert here.
    "causal_thres": "value_0.5",
}

# Upstream's own reproduc() defaults, applied here because reproduc() is called only by main().
FROZEN_CUDNN_DETERMINISTIC = True
FROZEN_CUDNN_BENCHMARK = False


def frozen_args(n_nodes: int) -> dict:
    args = json.loads(json.dumps(FROZEN_CUTS_ARGS))     # a deep copy, so the constant stays frozen
    args["n_nodes"] = int(n_nodes)
    return args


def project_graph(graph_logits: np.ndarray, input_step: int):
    """``[effect, cause, lag]`` logits -> ``[cause, effect]`` pair score, lag argmax, lag scores.

    Lag axis is oldest-first: index ``k`` is lag ``input_step - k``, from upstream's window slice
    ``data[data_t - input_step : data_t]`` against target ``data[data_t]``."""
    p = 1.0 / (1.0 + np.exp(-np.asarray(graph_logits, dtype=float)))
    p = np.transpose(p, (1, 0, 2))                      # [effect, cause, lag] -> [cause, effect, lag]
    pair_score = p.max(axis=2)                          # upstream's own summary (utils/misc.py:41)
    lag_argmax = (int(input_step) - p.argmax(axis=2)).astype(int)
    # Reindexed onto the benchmark's lag order, so entry [j, i, tau - 1] is lag tau.
    lag_scores = np.stack([p[:, :, int(input_step) - tau]
                           for tau in range(1, int(input_step) + 1)], axis=2)
    return pair_score, lag_argmax, lag_scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True, help=".npy of the (T, N) observed record")
    ap.add_argument("--out", required=True, help="result .json, written only on success")
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    sys.path.insert(0, str(VENDOR))
    import torch
    from omegaconf import OmegaConf
    from cuts_main import CUTS                          # vendored, unmodified
    from utils.logger import MyLogger                   # vendored, unmodified
    from utils.misc import prepross_data                # vendored, unmodified

    # Repeats upstream's reproduc(), which only its own main() calls; NumPy seeds the batch shuffle.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = FROZEN_CUDNN_DETERMINISTIC
    torch.backends.cudnn.benchmark = FROZEN_CUDNN_BENCHMARK

    record = np.load(args.record)                       # (T, N)
    if record.ndim != 2:
        raise SystemExit(f"expected a (T, N) record, got shape {record.shape}")
    n_nodes = int(record.shape[1])
    if record.shape[0] - FROZEN_INPUT_STEP < FROZEN_BATCH_SIZE:
        # A short record yields no batch; refuse rather than return an untrained graph.
        raise SystemExit(f"record of length {record.shape[0]} yields no full batch at "
                         f"batch_size={FROZEN_BATCH_SIZE}, input_step={FROZEN_INPUT_STEP}")

    data = prepross_data(record[:, :, None])            # upstream's own per-node standardization
    mask = np.ones_like(data)                           # the records are fully observed

    opt = OmegaConf.create(frozen_args(n_nodes))
    # Redirection off: MyLogger rebinds sys.stdout when on; tensorboard off but still imported.
    log = MyLogger(args.log_dir, stderr=False, tensorboard=False, stdout=False)

    t0 = time.time()
    model = CUTS(opt, log, device=args.device)
    model.train(data, mask, data, None)                 # true_cm=None: truth is withheld
    elapsed = time.time() - t0

    graph_logits = model.graph.detach().cpu().numpy()   # (N, N, input_step)
    if graph_logits.shape != (n_nodes, n_nodes, FROZEN_INPUT_STEP):
        raise SystemExit(f"upstream returned a graph of shape {graph_logits.shape}, expected "
                         f"{(n_nodes, n_nodes, FROZEN_INPUT_STEP)}")
    pair_score, lag_argmax, lag_scores = project_graph(graph_logits, FROZEN_INPUT_STEP)

    assert pair_score.shape == (n_nodes, n_nodes), pair_score.shape
    assert lag_argmax.shape == (n_nodes, n_nodes), lag_argmax.shape
    assert np.all(np.isfinite(pair_score)), "non-finite pair score"
    assert lag_argmax.min() >= 1 and lag_argmax.max() <= FROZEN_INPUT_STEP, "lag out of range"

    # CUTS claims no nominal level, so the set stays empty rather than inventing an operating point.
    selected = np.zeros((n_nodes, n_nodes), dtype=bool)

    peak = (torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None
    payload = {
        "status": "ok",
        "elapsed_s": round(elapsed, 2),
        "peak_gpu_mib": None if peak is None else round(peak, 1),
        "scores_shape": list(pair_score.shape),
        "all_finite": bool(np.all(np.isfinite(pair_score))),
        "true_cm_is_none": True,
        "score_granularity": "lagged",
        "recovery_eligible": False,
        "native_selected_set": False,
        "native_selected_reason": ("CUTS exposes no nominal level; its causal_thres string is a "
                                   "plotting aid, so no native selected set is emitted"),
        "orientation": "transposed to [cause, effect]",
        "lag_axis": "oldest-first: index k is lag (input_step - k)",
        "seed": args.seed,
        "n_nodes": n_nodes,
        "input_step": FROZEN_INPUT_STEP,
        "batch_size": FROZEN_BATCH_SIZE,
        "total_epoch": FROZEN_TOTAL_EPOCH,
        "upstream_commit": UPSTREAM_COMMIT,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    # The arrays land first, so result.json existing implies the arrays beside it are complete.
    out = Path(args.out)
    arrays_final = out.with_suffix(".arrays.npz")
    arrays_tmp = out.with_suffix(".arrays.npz.tmp")
    with open(arrays_tmp, "wb") as fh:
        np.savez_compressed(fh, pair_score=pair_score, lag_argmax=lag_argmax, selected=selected,
                            lag_scores=lag_scores)
    os.replace(arrays_tmp, arrays_final)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
