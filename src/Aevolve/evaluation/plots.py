"""Standalone benchmark curves and independent difficulty histograms."""

import math


def plot(spec, scores, distributions, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from .trajectories import BINS

    colors = {arm: plt.get_cmap("tab10")(i % 10) for i, arm in enumerate(spec.arms)}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    fig.suptitle(f"{spec.name}: initial E{spec.initial_epoch}; MATH500 + OMNI600, K8")
    for ax, cohort in zip(axes, ("ALL", "math500", "omni600")):
        baseline = next(r["accuracy"] for r in scores if r["arm"] == "initial" and r["cohort"] == cohort)
        ax.axhline(100 * baseline, color="gray", linestyle="--", label=spec.baseline_label)
        for arm in spec.arms:
            rows = sorted(
                [r for r in scores if r["arm"] == arm and r["cohort"] == cohort], key=lambda r: r["epoch"]
            )
            ax.plot(
                [0] + [r["epoch"] for r in rows],
                [100 * baseline] + [100 * r["accuracy"] for r in rows],
                marker="o",
                label=arm,
                color=colors[arm],
            )
        ax.set(title=cohort, xlabel="Continuation epoch", ylabel="K8 accuracy (%)")
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=7)
    fig.savefig(output / "benchmark_curves.png", dpi=180)
    plt.close(fig)
    for stream, name in [
        ("calibration", "difficulty_distributions.png"),
        ("measurement", "difficulty_independent_distributions.png"),
    ]:
        fig, axes = plt.subplots(
            math.ceil(len(spec.arms) / 2),
            2,
            figsize=(12, 4 * math.ceil(len(spec.arms) / 2)),
            squeeze=False,
            layout="constrained",
        )
        fig.suptitle(f"{spec.name}: {stream}; fixed questions within each arm")
        for ax in axes.flat:
            ax.set_visible(False)
        for ax, arm in zip(axes.flat, spec.arms):
            ax.set_visible(True)
            rows = sorted(
                [r for r in distributions if r["arm"] == arm and r["stream"] == stream],
                key=lambda r: r["epoch"],
            )
            x = np.arange(len(rows))
            bottom = np.zeros(len(rows))
            for group, color in zip(BINS, ["#555555", "#c8544d", "#e9b44c", "#309d80"]):
                values = np.array([100 * r[group] / r["questions"] for r in rows])
                ax.bar(x, values, bottom=bottom, label=group, color=color)
                bottom += values
            ax.set_xticks(x, [str(r["epoch"]) for r in rows])
            ax.set(
                title=arm, xlabel="Continuation epoch", ylabel="Fixed training questions (%)", ylim=(0, 100)
            )
        axes[0, 0].legend(fontsize=8)
        fig.savefig(output / name, dpi=180)
        plt.close(fig)
