"""Frozen Ring diagnostic: per-hop raw output norm, geometry loss and matching interventions."""

import torch

from loopmap_controlled.data.ring import rng_for

from ..data.ring import Dataset
from ..models.checkpoint import load_model
from ..storage import dump


@torch.inference_mode()
def measure(model, data, radius, samples, batch, seed, condition, loops):
    rng = rng_for(data.device, seed)
    clutter = rng_for(data.device, seed + 1000000)
    total = torch.zeros(radius, 4, device=data.device, dtype=torch.float64)
    for start in range(0, samples, batch):
        b = min(batch, samples - start)
        x, ref, y, h = data.sample(b, 2 * radius + 1, 1, rng)
        if condition == "independent":
            x[..., :32] = torch.randn(
                x[..., :32].shape, device=data.device, generator=clutter
            )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            pred = model(x, ref, loops)
        order = h.argsort(-1)[:, 1:]

        def by_hop(value, order=order, b=b):
            return value.gather(1, order).reshape(b, radius, 2)

        hits = by_hop((pred @ data.R.flatten(1).T).argmax(-1) == y)
        norm = by_hop(pred.norm(dim=-1) / (3**0.5))
        err = by_hop((pred - data.R[y].flatten(-2)).square().sum(-1) / 3)
        total[:, 0] += hits.all(-1).sum(0)
        total[:, 1] += hits.float().mean(-1).sum(0)
        total[:, 2] += norm.mean(-1).sum(0)
        total[:, 3] += err.mean(-1).sum(0)
    return (total / samples).cpu().tolist()


def run(a):
    torch.set_num_threads(4)
    model = load_model(a.weights, a.device)
    if a.loops > 1 and model.fusion is None:
        raise ValueError("Multiple rounds require loop weights")
    data = Dataset(a.device)
    conditions = ["original", "independent"]
    rows = []
    for radius in [32, 64]:
        for test_set in range(a.sets):
            seed = 10000 + 100 * radius + test_set
            for condition in conditions:
                scores = measure(
                    model, data, radius, a.samples, a.batch, seed, condition, a.loops
                )
                for hop, (ring, view, norm, loss) in enumerate(scores, 1):
                    rows.append(
                        {
                            "condition": condition,
                            "views": radius * 2 + 1,
                            "loops": a.loops,
                            "seed": seed,
                            "samples": a.samples,
                            "hop": hop,
                            "ring": ring,
                            "view": view,
                            "norm": norm,
                            "matrix_loss": loss,
                        }
                    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    dump(a.out, rows)
