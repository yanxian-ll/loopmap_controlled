"""Paired frozen-model topology experiments. No optimizers or checkpoint writes."""

import argparse
from pathlib import Path

from loopmap_controlled.simulation.cases import PANELS, panel

from ..simulation.experiment import run

NETWORKS = ("single_L2", "single_L4", "single_L8", "single_L16", "loop_L4")
CLASSIC = ("gt", "bfs", "multipath", "average")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels", nargs="+", choices=PANELS, default=["pilot"])
    p.add_argument("--cases", nargs="+")
    p.add_argument("--models", nargs="+")
    p.add_argument("--weights", type=Path)
    p.add_argument("--root", type=Path, help="Directory containing the trained models")
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--list", action="store_true")
    for flag, value in {
        "samples": 128,
        "batch": 8,
        "sets": 1,
        "loops": 32,
        "seed": 10000,
    }.items():
        p.add_argument("--" + flag, type=int, default=value)
    a = p.parse_args()
    cases = {c.name: c for group in a.panels for c in panel(group)}
    if a.cases:
        missing = set(a.cases) - cases.keys()
        if missing:
            p.error(
                f"Unknown cases {sorted(missing)}. Use --list with the chosen panels."
            )
        cases = {k: cases[k] for k in a.cases}
    if a.list:
        print(*cases, sep="\n")
        return
    if not a.out or min(a.samples, a.batch, a.loops, a.sets) < 1:
        p.error("Need --out and positive sizes")
    if a.weights:
        if a.models or a.root:
            p.error("--weights selects one checkpoint")
        paths = {"custom": a.weights}
    else:
        names = a.models or ["loop_L4"]
        if "all" in names:
            names = [*NETWORKS, *(n for n in names if n != "all")]
        if set(names) - set(NETWORKS) - set(CLASSIC):
            p.error("Unknown model name")
        if not a.root and set(names) - set(CLASSIC):
            p.error("Provide --root MODEL_DIR or --weights CHECKPOINT")
        paths = {n: None if n in CLASSIC else a.root / n / "model.pt" for n in names}
    run(a, cases, paths)
