import json

import torch

from .network import ARCHITECTURE, MatrixToy


def checkpoint_config(path):
    cfg = json.loads((path.parent / "config.json").read_text())
    # Older runs recorded the architecture under "variant". Some incompatible
    # checkpoints have identical tensor shapes, so check before loading weights.
    if cfg.get("architecture", cfg.get("variant")) != ARCHITECTURE:
        raise ValueError(f"Expected a {ARCHITECTURE} checkpoint")
    return cfg


def load_model(path, device):
    cfg = checkpoint_config(path)
    model = MatrixToy.from_config(cfg)
    if cfg.get("pretrained"):
        model.enable_loop()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False).to(device)
