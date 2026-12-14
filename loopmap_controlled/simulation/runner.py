import time

import numpy as np
import torch

from .graph import sample
from .metrics import metrics, solve


@torch.inference_mode()
def predict(model, x, ref, undo, loops):
    device = model.camera.device
    x, ref = x.to(device), ref.to(device)
    order = torch.as_tensor(undo, device=device)[..., None].expand(-1, -1, 9)
    preds = []
    delta = []
    prev = None
    times = []

    def clock():
        if x.is_cuda:
            torch.cuda.synchronize(device)
        return time.perf_counter()

    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
        start = clock()
        for frame, state in model.iterate_latent(x, ref, loops if model.fusion else 1):
            preds.append(model.decode(frame, state).gather(1, order))
            times.append(clock() - start)
            if prev is not None:
                delta.append((prev.float() - state.float()).square().mean().sqrt())
            prev = state
            start = clock()
    return (
        torch.stack(preds).cpu().numpy(),
        np.r_[np.nan, [v.item() for v in delta]],
        np.cumsum(times),
    )


def flops(model, n, k):
    d = model.d
    t = 13 * n
    pad = 32 * model.glob[0].h
    return (
        2
        * k
        * model.L
        * (24 * t * d * d + 2 * t * 13 * d + 2 * t * t * (d + pad))
        / 1e9
    )


def run_case(args, c, top, seed, data, name, model, write):
    g, _d, _edges, _low, meta = top
    batches = []
    elapsed = []
    deltas = []
    targets = []
    observations = []
    for i in range(0, args.samples, args.batch):
        b = min(args.batch, args.samples - i)
        x, ref, undo, y, obs = sample(
            c,
            top,
            data,
            int(np.random.SeedSequence([seed, i, 99]).generate_state(1)[0]),
            b,
        )
        targets.append(y)
        observations.append(obs)
        if model is None:
            start = time.perf_counter()
            pred = (
                data.R.numpy()[y].reshape(b, len(g), 9)
                if name == "gt"
                else solve(top, obs, name)
            )
            batches.append(pred[None])
            elapsed.append([time.perf_counter() - start])
        else:
            pred, delta, t = predict(model, x, ref, undo, args.loops)
            elapsed.append(t)
            deltas.append(delta * b)
            batches.append(pred)
    times = np.sum(elapsed, 0) * 1000 / args.samples
    delta = np.sum(deltas, 0) / args.samples if deltas else [None]
    base = {"case": c.name, "seed": seed, "model": name}
    for i, (row, hops, nodes) in enumerate(
        metrics(
            c,
            top,
            data.R.numpy(),
            np.concatenate(targets),
            np.concatenate(observations),
            np.concatenate(batches, 1),
        )
    ):
        key = dict(**base, loop=i + 1)
        write(
            "summary",
            dict(
                **base,
                **meta,
                **row,
                latent_rmse=delta[i],
                ms_scene=times[i],
                gflops=flops(model, len(g), i + 1) if model else None,
            ),
        )
        for h in hops:
            write("hops", dict(**key, **h))
        for node in nodes:
            write("nodes", dict(**key, **node))
    print(
        c.name,
        seed,
        name,
        i + 1,
        round(row["accuracy"], 4),
        row["view_radius"],
        flush=True,
    )
