"""MirageBench: controlled-confounding data, typed outputs, and POLE evaluation."""

from __future__ import annotations

from .adapters import run_cpss, run_knockoffs, run_method, run_pcmci_ci, run_sis, run_spectral
from .bench import BenchmarkInstance, LaggedScoreOutput, LaggedSetOutput, PairSummaryOutput
from .candidates import build_candidate_edges
from .pole import evaluate_pole
from .scm import generate_st_scm

__all__ = [
    "BenchmarkInstance", "LaggedScoreOutput", "LaggedSetOutput", "PairSummaryOutput",
    "build_candidate_edges", "evaluate_pole", "generate_st_scm", "run_cpss",
    "run_knockoffs", "run_method", "run_pcmci_ci", "run_sis", "run_spectral",
]
