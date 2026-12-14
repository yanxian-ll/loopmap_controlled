"""Named experiment panels. The same scene seeds are reused in each panel."""

from dataclasses import replace

from loopmap_controlled.simulation.graph import Case


def panel(name):
    if name == "pilot":
        return [
            Case("ring33", "ring", cols=33),
            Case("strip33", "strip", cols=33),
            Case("strip33-center", "strip", cols=33, ref="center"),
            Case("ladder", "grid", 2, 16),
            Case("grid", "grid", 4, 8),
            Case("bridge", "cluster", 4, 4, blocks=2),
            Case("hub", "hub", 4, 8, extra=1, links=8),
        ]
    if name == "ring":
        return [Case(f"ring{n}", "ring", cols=n) for n in [65, 129]]
    if name == "reference":
        return [
            Case(f"chain{n}-w{w}-{ref}", "strip", cols=n, ref=ref, along=w)
            for n in [17, 33, 65, 129]
            for w in [1, 2, 4]
            for ref in ["first", "quarter", "middle", "center", "last", "random"]
        ]
    if name == "shape":
        return [Case("ring64", "ring", cols=64)] + [
            Case(f"{kind}{r}x{c}-{ref}", kind, r, c, ref)
            for kind, r, c in [
                ("strip", 1, 64),
                ("grid", 2, 32),
                ("grid", 4, 16),
                ("grid", 8, 8),
                ("rewire", 4, 16),
                ("rewire", 8, 8),
            ]
            for ref in ["first", "center"]
        ]
    if name == "distance":
        return [Case(f"e16-{r}x{18 - r}", "grid", r, 18 - r) for r in [1, 3, 5, 7, 9]]
    if name == "overlap":
        return [
            Case(f"grid{r}x{c}-{a}-{s}", "grid", r, c, along=a, across=s)
            for r, c in [(8, 8), (4, 16), (8, 32)]
            for a, s in [(1, 1), (2, 1), (1, 2), (3, 1), (2, 2), (1, 3)]
        ]
    if name == "bridge":
        return [
            Case(
                f"bridge{b}x4x{c}-{m}-{mode}",
                "cluster",
                4,
                c,
                blocks=b,
                links=m,
                scope="bridges",
                **corrupt,
            )
            for b in [2, 4, 8]
            for c in [4, 8]
            for m in [1, 2, 4, 8]
            for mode, corrupt in [
                ("clean", {}),
                ("noise", {"noise": 5}),
                ("wrong", {"outliers": 0.2}),
            ]
        ]
    if name == "hub":
        return [Case("base", "grid", 8, 8)] + [
            Case(f"{kind}-{a}x{m}", kind, 8, 8, links=m, extra=a)
            for a in [1, 4]
            for m in [4, 8, 12]
            for kind in ["hub", "local", "shortcuts"]
        ]
    if name == "noise":
        bases = [
            Case("chain", "strip", cols=33),
            Case("ring", "ring", cols=33),
            Case("grid", "grid", 4, 8),
            Case("ladder", "grid", 2, 16),
        ]
        levels = {
            "noise": [1, 3, 5, 10],
            "outliers": [0.01, 0.05, 0.1, 0.2],
            "mismatch": [0.01, 0.05, 0.1, 0.2],
            "desc_noise": [0.1, 0.3, 0.5, 1.0],
        }
        return (
            bases
            + [
                replace(c, name=f"{c.name}-{field}-{v}", **{field: v})
                for c in bases
                for field, vs in levels.items()
                for v in vs
            ]
            + [
                Case(f"drop{drop}", "grid", 8, 8, along=2, across=2, drop=drop)
                for drop in [0, 0.1, 0.3, 0.5]
            ]
        )
    if name == "paths":
        return [
            Case(f"paths{p}-sigma{s}", "diamond", cols=8, paths=p, noise=s)
            for p in [1, 2, 3, 4]
            for s in [0, 1, 3, 5, 10]
        ]
    raise ValueError(name)


PANELS = (
    "pilot",
    "ring",
    "reference",
    "shape",
    "distance",
    "overlap",
    "bridge",
    "hub",
    "noise",
    "paths",
)
