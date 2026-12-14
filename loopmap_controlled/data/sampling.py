"""Training-only topology sampler; evaluation keeps fixed Ring settings."""

SAMPLING = "uniform-graph-radius"


def graph_radius(n, w):
    return (n // 2 + w - 1) // w


class GraphRadiusSampler:
    """Choose a reachable radius uniformly, then a valid (N, w) uniformly."""

    def __init__(self, max_views=65, max_w=4):
        if max_views < 3 or max_w < 1:
            raise ValueError("Invalid Ring topology bounds")
        groups = {}
        for n in range(3, max_views + 1):
            for w in range(1, max_w + 1):
                groups.setdefault(graph_radius(n, w), []).append((n, w))
        self.groups = {r: tuple(pairs) for r, pairs in sorted(groups.items())}
        self.radii = tuple(self.groups)

    def sample(self, rng):
        radius = rng.choice(self.radii)
        n, w = rng.choice(self.groups[radius])
        return n, w, radius


def sample_ring(py, sampler, a, step):
    if step < a.warm_steps:
        return py.randint(3, a.warm_views), 1
    if sampler is not None:
        return sampler.sample(py)[:2]
    return py.randint(3, 65), py.randint(1, 4)
