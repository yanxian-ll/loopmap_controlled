"""Aggregate complete Appendix H evaluations into a Figure 8 style report."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

COLORS = {2: "#88c9ef", 4: "#48a8e4", 8: "#147fce", 16: "#004eaa"}
LOOP_STYLES = {
    8: ("#00796e", "o", "-"),
    16: ("#cb5900", "^", "--"),
    32: ("#873d9d", "D", "-."),
}
MAX_PLOT_LAYERS = 50
INK = "#233956"


def collect(root):
    """Prefer a complete final evaluation over the latest interim snapshot."""
    for name in [*(f"single_L{n}" for n in COLORS), "loop_L4"]:
        folder = root / name
        snapshots = sorted(
            (folder / "interim").glob("[0-9]*/test"),
            key=lambda p: int(p.parent.name),
            reverse=True,
        )
        for test in [folder / "test", *snapshots]:
            if not (test / "per_hop.csv").is_file():
                continue
            meta = json.loads((test / "evaluation.json").read_text())
            if (
                meta["sets"],
                meta["samples"],
                meta["batch"],
                sorted(meta["radii"]),
            ) != (5, 512, 16, [32, 64]):
                continue
            loop = name == "loop_L4"
            passes = meta["loops"] if loop else 1
            df = pd.read_csv(test / "per_hop.csv")
            if len(df) != 5 * 96 * passes:
                continue
            if test.parent == folder:
                summary = folder / "summary.json"
                if not summary.exists() or Path(meta["weights"]).name != "model.pt":
                    continue
                step = json.loads(summary.read_text())["step"]
            else:
                step = int(test.parent.name)
            depth = int(name.split("_L")[1])
            if not (df.layers == depth).all():
                raise ValueError(f"Unexpected model depth in {test}")
            df["model"] = "Loop L4" if loop else f"L{depth}"
            df["step"] = step
            df["status"] = "Final" if step == (45000 if loop else 100000) else "Interim"
            yield df
            break


def graph(ax, w):
    angle = np.arange(12) * np.pi / 6
    x, y = np.sin(angle), np.cos(angle)
    for i in range(12):
        for j in range(i + 1, i + w + 1):
            ax.plot(x[[i, j % 12]], y[[i, j % 12]], lw=0.65, color="#899bab")
    ax.scatter(x, y, s=17, facecolor="white", edgecolor=INK, lw=0.8, zorder=3)
    ax.scatter(
        0, 1, s=100, marker="*", color="#ffcf40", edgecolor=INK, lw=0.7, zorder=4
    )
    ax.text(-1.45, 0, f"$w={w}$", ha="right", va="center", color=INK)
    ax.set(xlim=(-2.85, 1.35), ylim=(-1.28, 1.28), aspect="equal")
    ax.axis("off")


def plot(data, path):
    fig = Figure(figsize=(12.6, 4.05), layout="constrained")
    grid = fig.add_gridspec(
        4, 3, width_ratios=[0.51, 1, 1.15], height_ratios=[1, 1, 1, 0.42]
    )
    for i, w in enumerate([1, 2, 4]):
        a = fig.add_subplot(grid[i, 0])
        graph(a, w)
        if i == 0:
            a.set_title("Training view graphs", fontsize=11, color=INK)
    mid, right = [fig.add_subplot(grid[:3, i]) for i in [1, 2]]
    for ax, title in [
        (mid, "Layers vs. radius posed"),
        (right, "Per-hop accuracy"),
    ]:
        ax.set_title(title, fontsize=11, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#8394aa")
        ax.tick_params(colors=INK, labelsize=9)
        ax.grid(axis="y", color="#dce4ec", lw=0.7)
        ax.set_axisbelow(True)
    mid.set_xlabel("Radius posed", color=INK)
    mid.set_ylabel("Global-attention layers", color=INK)
    right.set_xlabel("Hop distance from the reference", color=INK)
    right.set_ylabel("Views posed correctly (%)", color=INK)
    right.set(xlim=(0.5, 32.5), ylim=(-3, 104), xticks=[1, 8, 16, 24, 32])
    right.axhline(90, color="#8394aa", ls="--", lw=1)
    r = np.linspace(1, 32, 256)
    mid.plot(r, r, ":", color=INK, label="One layer per hop")
    mid.plot(
        r, 1 + np.log2(r), color="#abbac6", lw=2.3, label=r"Doubling: $1+\log_2 r$"
    )
    mid.set(xlim=(0, 33), xticks=[0, 8, 16, 24, 32], ylim=(0, MAX_PLOT_LAYERS))
    for name, df in data[data.test_radius == 32].groupby("model", sort=False):
        depth = df.layers.iloc[0]
        stats = df[df.hop == 1].groupby("loop").radius_posed.agg(["mean", "min", "max"])
        loop = name == "Loop L4"
        if loop:
            complete = np.flatnonzero(stats["min"] == 32)
            if complete.size:
                stats = stats.iloc[: complete[0] + 1]
            stats = stats[stats.index * depth <= MAX_PLOT_LAYERS]
        m = stats["mean"].to_numpy()
        mid.errorbar(
            m,
            stats.index * depth,
            xerr=np.array([m - stats["min"].to_numpy(), stats["max"].to_numpy() - m]),
            fmt="o-" if loop else "s",
            mfc="white",
            mew=1.5,
            ms=5 if loop else 7,
            color="#00796e" if loop else COLORS[depth],
            capsize=3,
            label=name,
            zorder=4,
        )
        if loop:
            curves = {
                k: style for k, style in LOOP_STYLES.items() if k in df.loop.values
            }
            if not curves:
                curves[max(df.loop)] = LOOP_STYLES[8]
            for offset, (k, (color, marker, line)) in enumerate(curves.items()):
                acc = df[df.loop == k].groupby("hop").view_accuracy.mean() * 100
                if not acc.empty:
                    right.plot(
                        acc.index,
                        acc,
                        color=color,
                        marker=marker,
                        ls=line,
                        ms=4,
                        mfc="white",
                        markevery=(offset, len(curves)),
                        label=f"Loop L4 (K={k})",
                    )
        else:
            acc = df.groupby("hop").view_accuracy.mean() * 100
            right.plot(
                acc.index,
                acc,
                marker="s",
                ms=3,
                mfc="white",
                color=COLORS[depth],
                label=name,
            )
    # Keep the legends outside the data area as new checkpoints are added.
    for col, ax in enumerate((mid, right), start=1):
        legend = fig.add_subplot(grid[3, col])
        legend.axis("off")
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            legend.legend(
                handles,
                labels,
                loc="center",
                ncol=4,
                frameon=False,
                fontsize=8,
                labelcolor=INK,
                columnspacing=1.1,
                handlelength=2,
            )
    fig.savefig(path, dpi=200, facecolor="white")


def render_evaluation(out, loop):
    """Write a standalone report, then refresh any standard comparison directory."""
    out = Path(out)
    df = pd.read_csv(out / "per_hop.csv")
    depth = int(df.layers.iloc[0])
    if depth not in COLORS or (loop and depth != 4):
        return
    df["model"] = "Loop L4" if loop else f"L{depth}"
    render(out, [df])
    print("Ring report:", out / "ring_results.png")
    folder = out.parent
    if folder.parent.name == "interim" and folder.name.isdecimal():
        folder = folder.parent.parent
    expected = "loop_L4" if loop else f"single_L{depth}"
    if out.name == "test" and folder.name == expected and render(folder.parent):
        print("Combined ring report:", folder.parent / "ring_results.png")


def render(root, frames=None):
    from tempfile import TemporaryDirectory

    root = Path(root)
    with TemporaryDirectory(dir=root) as staging:
        if frames is None:
            frames = list(collect(root))
        if not frames:
            return False
        data = pd.concat(frames, ignore_index=True)
        paper = {"L2": 1, "L4": 3, "L8": 7, "L16": 12}
        rows = [
            "| Model | Paper (65) | Ring 65 | Last / next (65) | Ring 129 | Last / next (129) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, df in data.groupby("model", sort=False):
            passes = set(df.loop)
            for k in sorted({1, *LOOP_STYLES, max(passes)} & passes):
                label = name if name in paper else f"{name} (K={k})"
                cells = [label, str(paper.get(name, "—"))]
                for radius in (32, 64):
                    subset = df[(df.loop == k) & (df.test_radius == radius)]
                    mean = subset.loc[subset.hop == 1, "radius_posed"].mean()
                    scores = []
                    for offset in (0, 1):
                        values = subset.loc[
                            subset.hop == subset.radius_posed + offset, "ring_accuracy"
                        ]
                        scores.append(f"{values.mean():.2%}" if len(values) else "—")
                    cells.extend([f"{mean:.1f}", " / ".join(scores)])
                rows.append("| " + " | ".join(cells) + " |")
        rows.extend(
            [
                "",
                (
                    "Paper (65) gives the single-pass radii from [Figure 8](https://arxiv.org/pdf/2612.10865v1#page=16). "
                    "Last / next shows paired accuracy at each set’s last qualifying hop and the following hop, averaged over sets where that hop exists."
                ),
            ]
        )
        interim = [
            f"{df.model.iloc[0]} ({df.step.iloc[0]:,} steps"
            + (f", K=1–{df.loop.max()})" if df.model.iloc[0] == "Loop L4" else ")")
            for df in frames
            if "status" in df and df.status.iloc[0] == "Interim"
        ]
        if interim:
            rows.extend(["", "Interim checkpoints: " + ", ".join(interim) + "."])
        tmp = Path(staging) / "ring_results.png"
        plot(data, tmp)
        tmp.replace(root / "ring_results.png")
        (Path(staging) / "ring_results.md").write_text("\n".join(rows) + "\n")
        (Path(staging) / "ring_results.md").replace(root / "ring_results.md")
        return True
