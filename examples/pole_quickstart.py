"""Generate one small instance, run SIS, and evaluate its supported POLE layers."""

from __future__ import annotations

import json

from miragebench.adapters import run_sis
from miragebench.bench import BenchmarkInstance
from miragebench.candidates import build_candidate_edges
from miragebench.pole import evaluate_pole
from miragebench.scm import generate_st_scm


scm = generate_st_scm(
    n_nodes=6,
    max_lag=2,
    n_timesteps=300,
    edge_density=0.08,
    confounding_strength=1.0,
    n_latent=1,
    group_size=6,
    seed=7,
)
candidates = build_candidate_edges(n_nodes=6, max_lag=2)
instance = BenchmarkInstance(
    record=scm.data,
    n_nodes=6,
    max_lag=2,
    candidate_edges=candidates,
    metadata={"distances": scm.distances},
)

# SIS is a genuine selected-set method here: it returns both scores and a native top-6 set.
output = run_sis(instance, top_n=6, seed=7)
result = evaluate_pole(
    output,
    true_edges=scm.true_edges,
    n_nodes=6,
    candidate_edges=candidates,
    shared_budget=6,
)

print(json.dumps(result, indent=2, sort_keys=True))
