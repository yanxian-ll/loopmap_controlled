"""Appendix H five-set evaluation with independent seeds and per-hop output."""

import argparse
from pathlib import Path

import torch

from ..evaluation.report import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--radii", nargs="+", type=int, default=[32, 64])
    p.add_argument("--loops", type=int, default=32)
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--sets", type=int, default=5)
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    if min(a.samples, a.sets, a.batch, a.loops, *a.radii) < 1 or len(
        set(a.radii)
    ) != len(a.radii):
        p.error("Use positive sizes and distinct radii")
    torch.set_num_threads(4)
    run(a)
    out = Path(a.out)
    if out.name == "test" and out.parent.name in {
        "single_L2",
        "single_L4",
        "single_L8",
        "single_L16",
        "loop_L4",
    }:
        from ..evaluation.figures import render

        if render(out.parent.parent):
            print("Ring report:", out.parent.parent / "ring_results.png")
