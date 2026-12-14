import json
import math
import os
import random
from pathlib import Path

import torch
from torch import nn

from loopmap_controlled.data.ring import Dataset, rng_for
from loopmap_controlled.storage import atomic_save, dump

from ..data.sampling import GraphRadiusSampler, sample_ring
from ..evaluation.ring import evaluate
from ..models.network import ARCHITECTURE, MatrixToy
from .losses import pose_loss
from .stopping import EarlyStop


def train(a, state=None):
    out = Path(a.out) if a.out else None
    if out is not None and state is None:
        out.mkdir(parents=True, exist_ok=False)
        (out / "config.json").write_text(
            json.dumps(dict(vars(a), architecture=ARCHITECTURE), indent=2)
        )
    if torch.device(a.device).type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    stop = EarlyStop(a.target_radius, a.patience)
    torch.manual_seed(a.seed + a.layers)
    py = random.Random(a.seed)
    data = Dataset(a.device)
    rng = rng_for(a.device, a.seed + 100)
    model = MatrixToy.from_config(vars(a)).to(a.device)
    loop = bool(a.pretrained)
    if a.init_single and state is None:
        model.load_state_dict(
            torch.load(a.init_single, map_location="cpu", weights_only=True)
        )
    if loop and state is None:
        model.load_state_dict(
            torch.load(a.pretrained, map_location="cpu", weights_only=True)
        )
    if loop:
        model.enable_loop()
        rng = rng_for(a.device, a.seed + 200)
        py.seed(a.seed + 200)
    opt = torch.optim.AdamW(model.parameters(), betas=(0.9, 0.95), weight_decay=0.05)
    probes = []
    limit = a.stop_after or a.steps
    sampler = GraphRadiusSampler() if a.sampling == "radius" else None
    loss_sum = torch.zeros((), device=a.device)
    start = 0
    if state is not None:
        start = state["step"]
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        stop = EarlyStop(**state["stopping"])
        probes = state["probes"]
        py.setstate(state["topology_rng"])
        rng.set_state(state["data_rng"])
        torch.set_rng_state(state["cpu_rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device=a.device)
        print(f"Resuming after update {start}", flush=True)
        del state
    last_probe = start
    for s in range(start, limit):
        n, w = sample_ring(py, sampler, a, s)
        k = py.randint(1, 8) if loop else 1
        x, ref, y, _ = data.sample(a.batch, n, w, rng)
        opt.param_groups[0]["lr"] = a.lr * (1 + math.cos(math.pi * s / a.steps)) / 2
        opt.zero_grad(set_to_none=True)
        loss = x.new_zeros(())
        for lo in range(0, a.batch, a.micro_batch):
            batch = slice(lo, lo + a.micro_batch)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                pred = model(x[batch], ref[batch], k)
            part = pose_loss(pred, y[batch], ref[batch], data.R, a.batch, a.objective)
            part.backward()
            loss += part.detach()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        loss_sum += loss
        if out is not None and s + 1 in a.save_steps:
            atomic_save(model.state_dict(), out / f"step_{s + 1}.pt")
        if (s + 1) % a.probe == 0 or s + 1 == limit:
            mean_loss = loss_sum.item() / (s + 1 - last_probe)
            loss_sum.zero_()
            last_probe = s + 1
            for radius in [32, 64] if out is None else [1, 4, 32, 64]:
                rounds = 8 if loop else 1
                acc = evaluate(
                    model,
                    data,
                    radius,
                    rounds,
                    a.probe_samples,
                    10000 + radius,
                    min(16, a.probe_samples) if out is None else 4,
                )[-1]
                row = {
                    "step": s + 1,
                    "loop": rounds,
                    "radius": radius,
                    "loss": loss.item(),
                    "mean_loss": mean_loss,
                    "train_n": n,
                    "train_w": w,
                    "train_k": k,
                    "lr": opt.param_groups[0]["lr"],
                    "view": acc[0, 1].item(),
                    "ring": acc[0, 0].item(),
                    "ring2": acc[1, 0].item() if radius > 1 else None,
                    "ring3": acc[2, 0].item() if radius > 2 else None,
                    "posed": int((acc[:, 0] >= 0.9).cumprod(0).sum()),
                }
                if radius == 32:
                    reason = stop.update(row["posed"])
                if out is not None:
                    probes.append(row)
                print(row, flush=True)
            if out is not None:
                dump(out / "probes.csv", probes)
                atomic_save(model.state_dict(), out / "model.pt")
                # Probe boundaries have no pending gradients or partial loss sums.
                atomic_save(
                    {
                        "config": dict(vars(a), architecture=ARCHITECTURE),
                        "step": s + 1,
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "stopping": vars(stop),
                        "probes": probes,
                        "topology_rng": py.getstate(),
                        "data_rng": rng.get_state(),
                        "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(a.device)
                        if loss.is_cuda
                        else None,
                        "reason": reason,
                    },
                    out / "resume.pt",
                )
            if reason or s + 1 == limit:
                summary = {
                    "step": s + 1,
                    "reason": reason or "budget",
                    "best_radius_65": stop.best,
                }
                if out is not None:
                    (out / "summary.json").write_text(json.dumps(summary, indent=2))
                print(summary, flush=True)
                return summary
