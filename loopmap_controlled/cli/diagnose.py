"""Frozen Ring diagnostic: per-hop raw output norm, geometry loss and matching interventions."""

import argparse
from pathlib import Path

from ..evaluation.diagnostics import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--sets", type=int, default=1)
    p.add_argument("--loops", type=int, default=1)
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    if min(a.samples, a.sets, a.loops, a.batch) < 1:
        p.error("Positive sizes required")
    run(a)
