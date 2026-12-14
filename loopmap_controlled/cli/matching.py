"""Break descriptor correspondences while preserving every rotation and label."""

import argparse
from pathlib import Path

from ..evaluation.matching import probe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)

    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--device", default="cuda")
    p.add_argument("--radius", type=int, default=32)
    args = p.parse_args()
    if min(args.radius, args.samples) < 1:
        p.error("Radius and sample count must be positive")
    probe(args)
