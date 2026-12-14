"""Synthetic rotation-group scenes on a ring."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation


class Dataset:
    def __init__(self, device, landmark_encoding="direct-relative"):
        self.device = device
        if landmark_encoding != "direct-relative":
            raise ValueError(f"Unknown landmark encoding: {landmark_encoding}")
        self.landmark_encoding = landmark_encoding
        group = Rotation.create_group("I")
        r = group.as_matrix()
        prod = np.einsum("aij,bjk->abik", r, r)
        table = np.einsum("abij,cij->abc", prod, r).argmax(-1)
        assert np.max(np.abs(prod - r[table])) < 1e-7
        identity = np.argmax(np.einsum("aii->a", r))
        # SciPy supplies xyzw; use canonical wxyz throughout the model.
        # At 180 degrees, break the w=0 sign tie by the first nonzero axis component.
        q = group.as_quat()[:, [3, 0, 1, 2]].copy()
        q[np.abs(q) < 1e-12] = 0.0
        first = np.argmax(q != 0, axis=1)
        q *= np.where(q[np.arange(len(q)), first] < 0, -1.0, 1.0)[:, None]
        self.Q = torch.tensor(q, dtype=torch.float32, device=device)
        self.R = torch.tensor(
            r, dtype=torch.float32, device=device
        )  # Geometry oracle only.
        self.mul = torch.tensor(table, device=device)
        self.inv = torch.tensor(np.argmax(table == identity, axis=1), device=device)
        self.topologies = {}

    def sample(self, b, n, w, rng):
        dev = self.device

        def rand(*s):
            return torch.randn(*s, device=dev, generator=rng)

        def ri(*s):
            return torch.randint(60, s, device=dev, generator=rng)

        if (n, w) not in self.topologies:
            edges = sorted(
                {
                    tuple(sorted((i, (i + j) % n)))
                    for i in range(n)
                    for j in range(1, w + 1)
                    if i != (i + j) % n
                }
            )
            slots = [0] * n
            vv = []
            ss = []
            ee = []
            for k, (i, j) in enumerate(edges):
                for v in (i, j):
                    vv.append(v)
                    ss.append(slots[v])
                    ee.append(k)
                    slots[v] += 1
            self.topologies[n, w] = (
                len(edges),
                *[torch.tensor(t, device=dev) for t in (vv, ss, ee)],
            )
        e, vv, ss, ee = self.topologies[n, w]
        rot = ri(b, n)
        y = self.mul[self.inv[rot[:, :1]], rot]
        # Consume the legacy 41-wide random draw so seeded scenes and
        # permutations stay identical to the matrix experiment.
        # Only 36 values (32 descriptor + 4 quaternion) enter the model.
        clutter_desc = rand(b, n, 12, 41)[..., :32]
        x = torch.cat((clutter_desc, self.Q[ri(b, n, 12)]), dim=-1)
        desc = rand(b, e, 32)
        ri(b, e)  # Preserve seeded scene alignment with the previous matrix experiment.
        x[:, vv, ss, :32] = desc[:, ee]
        neighbor = vv.reshape(-1, 2).flip(1).flatten()
        x[:, vv, ss, 32:] = self.Q[self.mul[self.inv[rot[:, vv]], rot[:, neighbor]]]
        p = rand(b, n, 12).argsort(-1)
        x = x.gather(2, p[..., None].expand(-1, -1, -1, 36))
        h = torch.arange(n, device=dev)
        h = (torch.minimum(h, n - h) + w - 1) // w
        p = rand(b, n).argsort(-1)
        x = x.gather(1, p[..., None, None].expand(-1, -1, 12, 36))
        return x, p == 0, y.gather(1, p), h[p]


def rng_for(dev, seed):
    return torch.Generator(device=dev).manual_seed(seed)
