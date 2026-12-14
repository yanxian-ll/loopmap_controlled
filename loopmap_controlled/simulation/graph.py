"""Synthetic covisibility graphs and paired rotations for frozen LoopMap models."""

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np
import torch
from scipy.spatial.transform import Rotation

SLOTS = 12


@dataclass(frozen=True)
class Case:
    name: str
    kind: str
    rows: int = 1
    cols: int = 65
    ref: str = "first"
    along: int = 1
    across: int = 1
    blocks: int = 1
    links: int = 1
    extra: int = 0
    paths: int = 1
    drop: float = 0
    noise: float = 0
    outliers: float = 0
    mismatch: float = 0
    desc_noise: float = 0
    scope: str = "all"

    def __post_init__(self):
        if any(not 0 <= p <= 1 for p in (self.drop, self.outliers, self.mismatch)):
            raise ValueError("Invalid corruption probability")
        if self.scope not in ("all", "bridges"):
            raise ValueError("Invalid noise scope")
        if min(self.desc_noise, self.noise) < 0:
            raise ValueError("Negative noise")
        if self.kind not in (
            "ring",
            "strip",
            "grid",
            "rewire",
            "cluster",
            "hub",
            "local",
            "shortcuts",
            "diamond",
        ):
            raise ValueError(f"Unknown topology: {self.kind}")
        if (
            min(self.rows, self.blocks, self.along, self.paths) < 1
            or self.cols < 2
            or self.across < 0
        ):
            raise ValueError("Invalid graph shape")


def graph(c, seed):
    """Nodes have consecutive physical IDs. Layout is evaluation metadata only."""
    g = nx.Graph()
    rng = np.random.default_rng(seed)
    n = c.rows * c.cols
    if c.kind == "diamond":
        # c.cols edges on each of p internally disjoint source-to-target paths.
        target = 1 + c.paths * (c.cols - 1)
        for j in range(c.paths):
            line = (
                [0] + [1 + j * (c.cols - 1) + i for i in range(c.cols - 1)] + [target]
            )
            nx.add_path(g, line)
            for i, v in enumerate(line):
                g.nodes[v]["xy"] = (i, 0 if v in (0, target) else j - (c.paths - 1) / 2)
    else:
        for b in range(c.blocks):
            for v in range(n):
                i, j = divmod(v, c.cols)
                u = v + n * b
                g.add_node(u, xy=(j + b * (c.cols + 1), i), region=b)
                for k in range(1, c.along + 1):
                    if c.kind == "ring":
                        g.add_edge(u, (u + k) % n)
                    elif j + k < c.cols:
                        g.add_edge(u, u + k)
                for k in range(1, c.across + 1):
                    if i + k < c.rows:
                        g.add_edge(u, u + k * c.cols)
        if c.kind == "cluster":
            if c.links > n:
                raise ValueError("Too many links")
            # Add nested bridge sets, starting at the shared boundary.
            for b in range(1, c.blocks):
                for k in range(c.links):
                    i, j = k % c.rows, k // c.rows
                    g.add_edge(
                        (b - 1) * n + i * c.cols + c.cols - 1 - j,
                        b * n + i * c.cols + j,
                        bridge=True,
                    )
        if c.kind == "rewire":
            for _ in range(32):
                h = g.copy()
                nx.double_edge_swap(
                    h,
                    nswap=g.number_of_edges(),
                    max_tries=100 * g.number_of_edges(),
                    seed=int(rng.integers(2**31)),
                )
                if nx.is_connected(h):
                    g = h
                    break
            else:
                raise ValueError("Unable to generate connected rewiring")
        if c.kind in ("hub", "local", "shortcuts"):
            # Each extra node contributes exactly links edges. No hub-to-hub edges.
            if c.links > min(n, SLOTS):
                raise ValueError("Invalid auxiliary degree")
            coords = np.asarray([g.nodes[i]["xy"] for i in range(n)])
            order = rng.permutation(n)
            for j in range(c.extra):
                anchor = order[j % n]
                if c.kind == "shortcuts":
                    options = [
                        (u, v)
                        for u in range(n)
                        for v in range(u + 1, n)
                        if g.degree[u] < SLOTS
                        and g.degree[v] < SLOTS
                        and not g.has_edge(u, v)
                        and np.linalg.norm(coords[u] - coords[v])
                        >= max(c.rows, c.cols) / 2
                    ]
                    added = 0
                    for idx in rng.permutation(len(options)):
                        u, v = options[idx]
                        if max(g.degree[u], g.degree[v]) < SLOTS:
                            g.add_edge(u, v)
                            added += 1
                            if added == c.links:
                                break
                    if added != c.links:
                        raise ValueError("Insufficient available shortcuts")
                    continue
                xy = coords[anchor]
                g.add_node(n + j, xy=tuple(xy + 0.25), aux=True)
                if c.kind == "local":
                    ids = np.argsort(
                        np.linalg.norm(coords - xy, axis=1), kind="stable"
                    )[: c.links]
                else:
                    # Farthest-point sampling over low-altitude views.
                    ids = [anchor]
                    for _ in range(c.links - 1):
                        dist = np.linalg.norm(coords[:, None] - coords[ids], axis=2)
                        ids.append(int(dist.min(axis=1).argmax()))
                g.add_edges_from((n + j, int(i)) for i in ids)
    if nx.number_of_selfloops(g) or not nx.is_connected(g):
        raise ValueError("Expected a connected simple graph")
    if c.drop:
        # Sample deletions without losing any nodes. Keep the achieved rate.
        initial = g.number_of_edges()
        edges = list(g.edges())
        for idx in rng.permutation(initial):
            if initial - g.number_of_edges() >= round(initial * c.drop):
                break
            u, v = edges[idx]
            attrs = g[u][v].copy()
            g.remove_edge(u, v)
            if not nx.is_connected(g):
                g.add_edge(u, v, **attrs)
        g.graph["removed_fraction"] = 1 - g.number_of_edges() / initial
    if max(dict(g.degree).values()) > SLOTS:
        raise ValueError("Graph exceeds the 12-patch limit")
    return g


def topology(c, seed):
    g = graph(c, seed)
    n = len(g)
    dist = nx.floyd_warshall_numpy(g, nodelist=list(range(n)), weight=None).astype(int)
    ecc = dist.max(1)
    xy = np.asarray([g.nodes[i]["xy"] for i in range(n)])
    low = np.array([not g.nodes[i].get("aux", False) for i in range(n)])
    spatial = int(np.linalg.norm(xy - xy[low].mean(0), axis=1).argmin())
    choices = {
        "first": 0,
        "last": n - 1,
        "middle": n // 2,
        "quarter": (n - 1) // 4,
        "center": int(ecc.argmin()),
        "spatial": spatial,
        "random": int(np.random.default_rng(seed + 1).integers(n)),
    }
    ref = choices[c.ref]
    edges = np.asarray(sorted(tuple(sorted(e)) for e in g.edges()), dtype=int)
    meta = {
        "n": n,
        "edges": len(edges),
        "ref": ref,
        "eccentricity": int(ecc[ref]),
        "diameter": int(ecc.max()),
        "graph_radius": int(ecc.min()),
        "mean_degree": 2 * len(edges) / n,
        "max_degree": max(dict(g.degree).values()),
        "mean_distance": float(dist.sum() / (n * (n - 1))),
        "mean_from_ref": float(dist[ref].sum() / (n - 1)),
        "connectivity": nx.edge_connectivity(g),
        "cycle_rank": len(edges) - n + 1,
        "clustering": nx.average_clustering(g),
        "algebraic_connectivity": float(
            np.linalg.eigvalsh(nx.laplacian_matrix(g).toarray())[1]
        ),
        "drop_actual": g.graph.get("removed_fraction", 0.0),
    }
    return g, dist, edges, low, meta


def sample(c, top, data, seed, b):
    """Common random numbers across references, topology interventions and models.

    Generate on CPU, including the rotation-group labels. Only x and ref are model inputs.
    """
    g, _dist, edges, _low, meta = top
    n = meta["n"]
    ref = meta["ref"]
    e = len(edges)
    u, v = edges.T
    rng = np.random.default_rng(seed)
    # Reserve streams by physical node, independent of graph edges and reference.
    rot = rng.integers(60, size=(n, b)).T
    R = data.R.numpy()
    Q = data.Q.numpy()
    true = R[rot]
    obs = true[:, u].transpose(0, 1, 3, 2) @ true[:, v]
    selected = np.array(
        [c.scope == "all" or g[a][z].get("bridge", False) for a, z in edges], dtype=bool
    )
    # A deterministic stream per edge preserves the measurements on common edges.
    draws = np.stack(
        [
            np.random.default_rng([seed, 123, int(a), int(z)]).standard_normal(
                (b, 70), dtype=np.float32
            )
            for a, z in edges
        ],
        axis=1,
    )

    def chosen(p, k):
        from scipy.special import ndtr

        return (ndtr(draws[:, :, k]) < p) & selected[None, :]

    if c.noise:
        rv = np.deg2rad(c.noise) * draws[:, :, 64:67] * selected[None, :, None]
        noise = Rotation.from_rotvec(rv.reshape(-1, 3)).as_matrix().reshape(b, e, 3, 3)
        obs = (obs @ noise).astype(np.float32)
    if c.outliers:
        # Uniform independent group rotation except for the original edge rotation.
        idx = data.mul.numpy()[data.inv.numpy()[rot[:, u]], rot[:, v]]
        other = (idx + np.random.default_rng([seed, 4]).integers(1, 60, (b, e))) % 60
        obs = np.where(chosen(c.outliers, 67)[..., None, None], R[other], obs)
    # Exactly reciprocal edge observations, even with noise.
    q = (
        Rotation.from_matrix(obs.reshape(-1, 3, 3))
        .as_quat()
        .reshape(b, e, 4)[:, :, [3, 0, 1, 2]]
    )
    desc = draws[:, :, :32]
    other = desc.copy()
    if c.desc_noise:
        other = (desc + c.desc_noise * draws[:, :, 32:64]) / math.sqrt(
            1 + c.desc_noise**2
        )
        other = np.where(selected[None, :, None], other, desc)
    if c.mismatch:
        # Substitute a descriptor from a different edge on only one endpoint.
        if e < 2:
            raise ValueError("Need at least two edges for mismatches")
        other = np.where(
            chosen(c.mismatch, 68)[:, :, None], np.roll(desc, 1, axis=1), other
        )
    rng = np.random.default_rng([seed, 1])
    x = rng.standard_normal((n, b, SLOTS, 36), dtype=np.float32).transpose(1, 0, 2, 3)
    x[..., 32:] = Q[
        np.random.default_rng([seed, 2])
        .integers(60, size=(n, b, SLOTS))
        .transpose(1, 0, 2)
    ]
    slot = np.zeros(n, int)
    for j, (a, z) in enumerate(edges):
        x[:, a, slot[a], :32] = desc[:, j]
        x[:, z, slot[z], :32] = other[:, j]
        x[:, a, slot[a], 32:] = q[:, j]
        x[:, z, slot[z], 32:] = q[:, j] * [1, -1, -1, -1]
        slot[a] += 1
        slot[z] += 1
    order = (
        np.random.default_rng([seed, 3])
        .random((n, b, SLOTS))
        .transpose(1, 0, 2)
        .argsort(2)
    )
    x = np.take_along_axis(x, order[..., None], axis=2)
    p = np.random.default_rng([seed, 5]).random((b, n)).argsort(1)
    y = data.mul.numpy()[data.inv.numpy()[rot[:, ref, None]], rot]
    return (
        torch.from_numpy(x[np.arange(b)[:, None], p]),
        torch.from_numpy(p == ref),
        p.argsort(1),
        y,
        obs,
    )
