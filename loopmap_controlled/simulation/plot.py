"""Plot propagation and spatial accuracy from an independent simulation directory."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter


def plot(path, model, step, cases):
    def read(name):
        data = pd.read_csv(path / f"{name}.csv")
        data = data[data.model == model]
        if cases:
            data = data[data.case.isin(cases)]
        if data.empty:
            raise ValueError("No matching results")
        return data

    summary = read("summary")
    hops = read("hops")
    nodes = read("nodes")
    if step not in summary.loop.unique():
        raise ValueError("Choose an evaluated loop")
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for i, (name, sub) in enumerate(summary.groupby("case", sort=False)):
        frame = sub.groupby("loop").mean(numeric_only=True)
        shell = (
            hops[(hops.case == name) & (hops.loop == step)]
            .groupby("hop")
            .view_accuracy.mean()
        )
        color = plt.cm.tab10(i % 10)
        for ax, x, y in zip(
            axes.flat,
            [
                frame.index,
                frame.index,
                shell.index,
                frame.gflops,
                frame.index,
                frame.index,
            ],
            [
                frame.accuracy,
                frame.view_radius,
                shell,
                frame.accuracy,
                frame.regression,
                frame.far_deg,
            ],
        ):
            ax.plot(
                x, y, color=color, label=name, lw=2, marker="." if len(y) < 2 else None
            )
        axes[1, 2].plot(frame.index, frame.local_deg, color=color, ls="--", lw=1.3)
    for i, (ax, title, label) in enumerate(
        zip(
            axes.flat,
            [
                "Posed views",
                "View radius at 90%",
                f"Accuracy at loop {step}",
                "Compute vs accuracy",
                "Correct to wrong",
                "Far vs local (dashed), degrees",
            ],
            [
                "Loop",
                "Loop",
                "Hop from reference",
                "Backbone GFLOPs per scene",
                "Loop",
                "Loop",
            ],
        )
    ):
        ax.set(title=title, xlabel=label)
        ax.grid(alpha=0.2)
        if i in [0, 2, 3, 4]:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if i in [0, 2, 3]:
            ax.set_ylim(0, 1.04)
    fig.suptitle(
        f"LoopMap   /   {model}     •     Frozen topology tests",
        x=0.055,
        ha="left",
        weight="bold",
        fontsize=16,
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=4,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.845))
    fig.savefig(path / f"{model}_k{step}.png", dpi=160)
    plt.close(fig)
    maps = nodes[nodes.loop == step]
    groups = list(maps.groupby("case", sort=False))
    fig, axs = plt.subplots(
        (len(groups) + 1) // 2,
        2,
        figsize=(12, 2.2 * ((len(groups) + 1) // 2)),
        squeeze=False,
        layout="constrained",
    )
    for ax in axs.flat:
        ax.axis("off")
    for ax, (case, sub) in zip(axs.flat, groups):
        data = sub.groupby(["x", "y"], as_index=False).accuracy.mean()
        points = ax.scatter(
            data.x,
            data.y,
            c=data.accuracy,
            cmap="viridis",
            vmin=0,
            vmax=1,
            s=min(160, 110000 / data.x.nunique() ** 2),
            marker="s",
        )
        ax.invert_yaxis()
        ax.set_title(case)
    fig.colorbar(
        points, ax=axs, label=f"Non-reference view accuracy, loop {step}", shrink=0.7
    )
    fig.savefig(path / f"{model}_map_k{step}.png", dpi=150)
    plt.close(fig)
