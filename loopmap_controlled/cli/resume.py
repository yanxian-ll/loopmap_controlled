"""Continue an interrupted training directory with its original schedule."""

import argparse
from pathlib import Path

import torch

from ..models.checkpoint import checkpoint_config
from ..training.engine import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    path = directory / "resume.pt"
    if not path.is_file():
        parser.error("Missing resume.pt. Inference weights cannot restore AdamW.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["config"].copy()
    if cfg != checkpoint_config(path):
        parser.error("Checkpoint and run configuration differ")
    if state["reason"] or state["step"] >= cfg["steps"]:
        parser.error("Run already finished")
    cfg.pop("architecture")
    cfg.update(out=str(directory), stop_after=None)
    torch.set_num_threads(4)
    (directory / "summary.json").unlink(missing_ok=True)
    train(argparse.Namespace(**cfg), state)
