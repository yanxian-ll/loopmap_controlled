"""Break descriptor correspondences while preserving every rotation and label."""

import torch

from loopmap_controlled.data.ring import Dataset, rng_for
from loopmap_controlled.models.checkpoint import load_model


@torch.no_grad()
def probe(a):
    model = load_model(a.weights, a.device)
    data = Dataset(a.device)
    rng = rng_for(a.device, 89245)
    noise = rng_for(a.device, 89246)
    rows = []
    for start in range(0, a.samples, 4):
        x, ref, y, h = data.sample(min(a.samples - start, 4), 2 * a.radius + 1, 1, rng)
        broken = x.clone()
        broken[..., :32] = torch.randn(
            x[..., :32].shape, device=x.device, generator=noise
        )
        ids = []
        for inputs in (x, broken):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                output = model(inputs, ref)
            scores = output @ data.R.flatten(1).T
            ids.append(scores.argmax(-1)[h == 1])
        rows.append(
            torch.stack((ids[0] == y[h == 1], ids[1] == y[h == 1], ids[0] == ids[1]))
        )
    values = torch.cat(rows, 1).float().mean(1).tolist()
    print(
        a.weights,
        a.samples,
        f"radius={a.radius}",
        dict(zip(["original", "independent", "unchanged"], values)),
    )
