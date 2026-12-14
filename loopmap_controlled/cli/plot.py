"""Plot propagation and spatial accuracy from an independent simulation directory."""

import argparse
from pathlib import Path

from ..simulation.plot import plot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--model", default="loop_L4")
    parser.add_argument("--loop", type=int, default=8)
    parser.add_argument("--cases", nargs="+")
    a = parser.parse_args()
    plot(a.path, a.model, a.loop, a.cases)
