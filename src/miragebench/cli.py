"""Small command-line entry points for release workflows."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from .classification import RecoveryProtocol, classify_recovery


def classify_main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify a complete replicated FDP grid under an explicit protocol.")
    parser.add_argument("--input", type=Path, help="CSV with selector,n_nodes,n_latent,confounding_strength,run,fdp[,power]")
    parser.add_argument("--protocol", type=Path, help="JSON file defining the complete comparison family")
    parser.add_argument("--output", type=Path, help="JSON output path; stdout when omitted")
    args = parser.parse_args()
    if args.input is None or args.protocol is None:
        parser.error("--input and --protocol are required")

    spec = json.loads(args.protocol.read_text())
    protocol = RecoveryProtocol(
        selectors=tuple(spec["selectors"]),
        n_values=tuple(int(v) for v in spec["n_values"]),
        h_values=tuple(int(v) for v in spec["h_values"]),
        repetitions=int(spec["repetitions"]),
        confounding_strength=float(spec["confounding_strength"]),
        q=float(spec.get("q", 0.1)),
        alpha=float(spec.get("alpha", 0.05)),
        bootstrap_samples=int(spec.get("bootstrap_samples", 10_000)),
        conservative_power=float(spec.get("conservative_power", 0.9)),
    )
    with args.input.open(newline="") as handle:
        result = classify_recovery(csv.DictReader(handle), protocol)
    payload = {
        "protocol": asdict(result["protocol"]),
        "cells": {"|".join(map(str, key)): value for key, value in result["cells"].items()},
        "boundaries": {"|".join(map(str, key)): value
                       for key, value in result["boundaries"].items()},
    }
    rendered = json.dumps(payload, indent=2, allow_nan=True) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")
