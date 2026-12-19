"""Reproducibility and run bookkeeping: seeding, self-describing run directories that are never
overwritten, file logging, and a JSON metrics file."""
from __future__ import annotations

import json
import logging
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and (if available) torch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        # torch is optional; Python and NumPy are seeded above, so the CPU path continues.
        pass


def make_run_dir(tag: str, seed: int, root: str | Path = "experiments") -> Path:
    """Create a fresh, self-describing run directory; never overwrite a prior run."""
    date = datetime.now().strftime("%Y-%m-%d")
    name = f"{date}_{tag}_seed{seed}"
    run_dir = Path(root) / name
    if run_dir.exists():
        stamp = datetime.now().strftime("%H%M%S")
        run_dir = Path(root) / f"{name}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def setup_logging(run_dir: Path) -> logging.Logger:
    """Log to both the run directory and stdout."""
    logger = logging.getLogger("run")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(run_dir / "run.log")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def save_json(obj: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
