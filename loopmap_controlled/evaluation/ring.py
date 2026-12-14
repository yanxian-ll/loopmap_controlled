import torch

from loopmap_controlled.data.ring import rng_for


@torch.no_grad()
def evaluate(model, data, radius, loops, samples, seed, batch):
    rng = rng_for(data.device, seed)
    counts = torch.zeros(loops, radius, 2, device=data.device)
    for start in range(0, samples, batch):
        b = min(samples - start, batch)
        x, ref, y, h = data.sample(b, 2 * radius + 1, 1, rng)
        order = h.argsort(-1)[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            for i, pred in enumerate(model.iterate(x, ref, loops)):
                with torch.autocast(x.device.type, enabled=False):
                    ids = (pred @ data.R.flatten(1).T).argmax(-1)
                hits = (ids == y).gather(1, order).reshape(b, radius, 2)
                counts[i, :, 0] += hits.all(-1).sum(0)
                counts[i, :, 1] += hits.sum((0, 2)) / 2
    return (counts / samples).cpu()
