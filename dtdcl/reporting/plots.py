"""Render headless training-loss and target-test accuracy plots."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot_learning_curves(output, config, runs):
    epochs = [row["epoch"] for row in runs[0]]
    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(10.4, 3.9), layout="constrained")
    label = f"Seed {config.seeds[0]}" if len(runs) == 1 else f"{len(runs)} seeds (mean +/- sample SD)"
    fig.suptitle(f"DT-DCL | {config.task} | {label}")

    def plot(ax, key, label, color, style="-"):
        values = np.asarray([[row[key] for row in run] for run in runs])
        mean = values.mean(axis=0)
        ax.plot(epochs, mean, label=label, color=color, linestyle=style, linewidth=1.5)
        if len(runs) > 1:
            sd = values.std(axis=0, ddof=1)
            ax.fill_between(epochs, mean - sd, mean + sd, color=color, alpha=0.13, linewidth=0)

    for key, label, color, style in (
        ("total_loss", "Total training loss", "#17649B", "-"),
        ("classification_loss", "Source classification", "#BD541C", "--"),
        ("contrastive_weighted", "Weighted contrastive", "#137C69", "-."),
        ("entropy_weighted", "Weighted target entropy", "#7B5299", ":"),
    ):
        plot(loss_ax, key, label, color, style)
    plot(acc_ax, "test_accuracy", "Target test accuracy", "#17649B")
    loss_ax.set(title="(a) Training loss", ylabel="Loss", ylim=(0, None))
    loss_ax.legend(loc="upper right", framealpha=1, edgecolor="none", fontsize=9)
    acc_ax.set(title="(b) Target test accuracy", ylabel="Accuracy (%)", ylim=(None, 102))
    for ax in (loss_ax, acc_ax):
        ax.set(xlabel="Training epoch", xticks=sorted({1, len(epochs), *range(50, len(epochs), 50)}))
        ax.grid(axis="y", color="0.89", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for extension in ("png", "svg"):
        fig.savefig(output / f"loss_and_accuracy.{extension}", dpi=300, facecolor="white")
    plt.close(fig)
