"""Train a matrix model with an explicit run budget."""

import argparse
from pathlib import Path

import torch

from ..models.checkpoint import checkpoint_config
from ..training.engine import train


def main():
    execute(trial=False)


def execute(trial):
    p = argparse.ArgumentParser(
        description="In-memory training, no output files." if trial else __doc__
    )
    if trial:
        p.set_defaults(out=None, save_steps=[], pretrained=None, init_single=None)
    else:
        p.add_argument("--out", required=True)
        p.add_argument("--pretrained", help="Single L4 weights for loop post-training")
        p.add_argument("--init-single", help="Single-pass weights for a warm start")
        p.add_argument("--save-steps", type=int, nargs="+", default=[])
    p.add_argument(
        "--target-radius",
        type=int,
        help="Stop when the 65-view probe reaches this radius",
    )
    p.add_argument(
        "--patience",
        type=int,
        help="Stop after this many probes without a larger 65-view radius",
    )
    p.add_argument("--probe-samples", type=int, default=128 if trial else 64)
    p.add_argument("--sampling", choices=("uniform", "radius"), default="uniform")
    p.add_argument("--objective", choices=("matrix", "group-ce"), default="matrix")
    p.add_argument("--device", default="cuda")
    p.add_argument("--lr", type=float)
    p.add_argument("--steps", type=int)
    p.add_argument(
        "--stop-after",
        type=int,
        help="Limit updates while retaining the full cosine schedule",
    )
    p.add_argument("--micro-batch", type=int)
    for key, default in {
        "width": 256,
        "heads": 8,
        "layers": 8 if trial else 4,
        "seed": 42,
        "batch": 64,
        "warm_steps": 0,
        "warm_views": 7,
        "probe": 500,
    }.items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    a = p.parse_args()
    if a.target_radius is not None and not 1 <= a.target_radius <= 32:
        p.error("--target-radius must be in [1,32]")
    if a.probe_samples < 1 or (a.patience is not None and a.patience < 1):
        p.error("Use positive probe sizes and patience")
    if a.pretrained or a.init_single:
        try:
            checkpoint_config(Path(a.pretrained or a.init_single))
        except (ValueError, FileNotFoundError) as error:
            p.error(str(error))
    if a.init_single and a.pretrained:
        p.error("Select either single warm start or loop post-training")
    if a.lr is None:
        a.lr = 0.001 if a.pretrained else 0.0005
    if a.pretrained and a.layers != 4:
        p.error("Loop post-training requires L4")
    if a.steps is None:
        a.steps = 45000 if a.pretrained else 100000
    if trial and a.stop_after is None:
        a.stop_after = min(a.steps, 1000)
    if a.stop_after is not None and not 1 <= a.stop_after <= a.steps:
        p.error("--stop-after must lie between 1 and --steps")
    if any(step < 1 or step > a.steps for step in a.save_steps) or not a.lr > 0:
        p.error("Invalid snapshot step or peak learning rate")
    if a.micro_batch is None:
        a.micro_batch = min(4 if a.pretrained else 16, a.batch)
    if not (
        3 <= a.warm_views <= 65
        and 0 <= a.warm_steps <= a.steps
        and min(a.batch, a.micro_batch, a.steps, a.probe, a.layers, a.width, a.heads)
        > 0
        and a.width % a.heads == 0
        and a.width % 2 == 0
    ):
        p.error("Invalid training sizes or topology")
    torch.set_num_threads(4)
    train(a)
