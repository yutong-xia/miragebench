"""Method name -> the files whose content decides its numbers, read by `sources_for`."""

from __future__ import annotations

# Consumers hash the registry at callable granularity, the other declared files whole.
REGISTRY_SOURCE = "scripts/worker/worker.py"
DEFAULT_SOURCES: tuple[str, ...] = (REGISTRY_SOURCE,)

# Paths are relative to the release root; an absent method falls back to DEFAULT_SOURCES.
ADAPTER_SOURCES: dict[str, tuple[str, ...]] = {
    "GVAR": ("scripts/worker/worker.py",),
    "NTS-NOTEARS": ("scripts/worker/worker.py",),
    "DYNOTEARS": ("scripts/worker/worker.py",),
    "TCDF": ("scripts/worker/worker.py",),
    "CUTS+": ("scripts/worker/worker.py", "src/miragebench/cutsplus_worker.py",
              "src/miragebench/cutsplus_adapter.py"),
    "Neural Granger (cLSTM)": (
        "scripts/worker/worker.py", "src/miragebench/bench/adapter_neural_granger_clstm.py"),
    "F-PCMCI": ("scripts/worker/worker.py", "scripts/worker/adapters_fpcmci.py"),
    "oCSE": ("scripts/worker/worker.py", "scripts/worker/adapters_ocse.py"),
    "TiMINo": ("scripts/worker/worker.py", "scripts/worker/adapters_timino.py",
                "scripts/worker/timino_run.R"),
    "TSCI": ("scripts/worker/worker.py", "scripts/worker/adapters_tsci.py"),
    "CUTS": ("scripts/worker/worker.py", "src/miragebench/cuts_worker.py"),
    "JRNGC": ("scripts/worker/worker.py",),
}


def sources_for(method: str) -> tuple[str, ...]:
    return tuple(ADAPTER_SOURCES.get(method, DEFAULT_SOURCES))
