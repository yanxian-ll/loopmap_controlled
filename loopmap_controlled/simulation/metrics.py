"""Oracle graph solvers and frozen model diagnostics in physical view order."""

import numpy as np


def project(m):
    u, _, v = np.linalg.svd(m.astype(np.float64))
    u[..., :, -1] *= np.linalg.det(u @ v)[..., None]
    return u @ v


def angle(a, b):
    return np.rad2deg(np.arccos(np.clip(((a * b).sum((-2, -1)) - 1) / 2, -1, 1)))


def solve(top, obs, method, steps=32):
    g, d, edges, _, meta = top
    ref = meta["ref"]
    p = np.zeros((len(obs), len(g), 3, 3))
    p[:, ref] = np.eye(3)
    counts = np.zeros(len(g))
    counts[ref] = 1
    adj = [[] for _ in g]
    for i, (u, v) in enumerate(edges):
        adj[u].append((v, obs[:, i]))
        adj[v].append((u, obs[:, i].swapaxes(-1, -2)))
    for i in d[ref].argsort():
        if i == ref:
            continue
        for j, r in adj[i]:
            if d[ref, j] + 1 == d[ref, i]:
                p[:, i] += counts[j] * (p[:, j] @ r.swapaxes(-1, -2))
                counts[i] += counts[j]
                if method == "bfs":
                    break
        p[:, i] = project(p[:, i] / counts[i])
    if method == "average":
        u, v = edges.T
        for _ in range(steps):
            acc = p.copy()
            np.add.at(
                acc.swapaxes(0, 1), u, (p[:, v] @ obs.swapaxes(-1, -2)).swapaxes(0, 1)
            )
            np.add.at(acc.swapaxes(0, 1), v, (p[:, u] @ obs).swapaxes(0, 1))
            p = project(acc)
            p = p[:, ref, None].swapaxes(-1, -2) @ p
    return p.reshape(len(obs), len(g), 9)


def first_hit(ratio, t):
    success = ratio >= t
    ok = success.any(0)
    return ok.mean(), (success.argmax(0)[ok] + 1).mean() if ok.any() else None


def metrics(c, top, R, y, obs, preds):
    g, d, edges, low, meta = top
    ref = meta["ref"]
    mask = low.copy()
    mask[ref] = False
    u, v = edges.T
    inside = (
        np.array([not g[a][b].get("bridge", False) for a, b in edges]) & low[u] & low[v]
    )
    far = np.argwhere(
        np.triu((d >= 0.75 * d[low][:, low].max()) & low[:, None] & low[None, :], 1)
    )
    if len(far) > 128:
        far = far[np.random.default_rng(0).choice(len(far), 128, replace=False)]
    a, b = far.T
    gt = R[y].astype(float)

    def relative(p, i, j):
        return p[:, i].swapaxes(-1, -2) @ p[:, j]

    local_gt = relative(gt, u, v)
    far_gt = relative(gt, a, b)
    regions = np.array([g.nodes[i].get("region", 0) for i in range(len(g))])
    prev = None
    ratios = []
    for k, pred in enumerate(preds, 1):
        hits = (pred @ R.reshape(60, 9).T).argmax(-1) == y
        h = hits[:, mask]
        ratios.append(h.mean(1))
        p = project(pred.reshape(*y.shape, 3, 3))
        p[:, ref] = np.eye(3)
        err = angle(p[:, mask], gt[:, mask])
        local = relative(p, u, v)
        err_edges = angle(local, local_gt)
        row = {
            "loop": k,
            "accuracy": h.mean(),
            "angle_deg": err.mean(),
            "p90_deg": np.percentile(err, 90),
            "local_deg": err_edges[:, inside].mean(),
            "local_acc": (
                (local[:, inside].reshape(len(y), -1, 9) @ R.reshape(60, 9).T).argmax(
                    -1
                )
                == (
                    local_gt[:, inside].reshape(len(y), -1, 9) @ R.reshape(60, 9).T
                ).argmax(-1)
            ).mean(),
            "last_region_acc": hits[:, mask & (regions == regions.max())].mean()
            if c.kind == "cluster"
            else None,
            "endpoint_deg": angle(p[:, -1], gt[:, -1]).mean()
            if c.kind == "diamond"
            else None,
            "far_deg": angle(relative(p, a, b), far_gt).mean(),
            "residual_deg": angle(local, obs).mean(),
            "bridge_deg": err_edges[:, ~inside].mean()
            if c.kind == "cluster" and (~inside).any()
            else None,
            "endpoint": hits[:, -1].mean() if c.kind == "diamond" else None,
            "recovery": h[~prev].mean() if prev is not None and (~prev).any() else None,
            "regression": (~h[prev]).mean()
            if prev is not None and prev.any()
            else None,
        }
        prev = h
        for t in [90, 95]:
            row[f"success{t}"], row[f"k{t}"] = first_hit(np.array(ratios), t / 100)
        hoprows = []
        ring = c.kind == "ring" and c.along == 1 and len(g) % 2 and not c.drop
        for hop in sorted(set(d[ref, mask])):
            shell = hits[:, mask & (d[ref] == hop)]
            hoprows.append(
                {
                    "hop": hop,
                    "views": shell.shape[1],
                    "view_accuracy": shell.mean(),
                    "ring_accuracy": shell.all(1).mean() if ring else None,
                }
            )
        for key in ["view", "ring"]:
            row[key + "_radius"] = (
                np.cumprod([s[key + "_accuracy"] >= 0.90 for s in hoprows]).sum()
                if key == "view" or ring
                else None
            )
        nodes = hits.mean(0)
        yield (
            row,
            hoprows,
            [
                {
                    "node": i,
                    "hop": d[ref, i],
                    "x": g.nodes[i]["xy"][0],
                    "y": g.nodes[i]["xy"][1],
                    "region": g.nodes[i].get("region", 0),
                    "accuracy": nodes[i],
                }
                for i in np.flatnonzero(mask)
            ],
        )
