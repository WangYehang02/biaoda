"""Render vector figures using the checked numerical tables."""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def finite_step(tables, destination):
    frame = pd.read_csv(tables / "finite_step.csv")
    x = np.arange(len(frame))
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.55), layout="constrained")
    for metric, label, color in (("var_ratio", "Variance retained", "#0d6e75"),
                                 ("covariance_relative_error", "Relative covariance error", "#a14f22"),
                                 ("sliced_w2", "Sliced W2", "#58458a")):
        axes[0].plot(x, frame[metric], "o-", label=label, color=color, markersize=4)
    axes[0].set_ylabel("Reference statistic")
    axes[0].legend(fontsize=7, frameon=False, loc="best")
    for ax, metric, ylabel in zip(axes[1:], ("auroc", "ap"), ("Macro AUROC (%)", "Macro AP (%)")):
        ax.plot(x, frame[metric], "o-", color="#203e65", markersize=4)
        ax.set_ylabel(ylabel)
    for ax in axes:
        ax.set(xticks=x, xticklabels=frame.step, xlabel="Euler steps")
        ax.grid(axis="y", alpha=.2)
    save(fig, destination, "finite_step_reference")


def holdout(tables, destination):
    frame = pd.read_csv(tables / "p2_p3_effects.csv")
    names = {"community": "Community centroid", "mlp_combined": "Conditional MLP",
             "gauss_full_combined_residual": "Conditional Gaussian"}
    subset = frame[(frame.stage == "P3") & (frame.layer == "geometry_fixed") & frame.comparator.isin(names)]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.5), layout="constrained", sharey=True)
    y = np.arange(3)
    for ax, metric in zip(axes, ("auroc", "ap")):
        part = subset[subset.metric == metric].set_index("comparator").loc[list(names)]
        err = np.stack((part["mean"] - part.low, part.high - part["mean"]))
        ax.errorbar(part["mean"], y, xerr=err, fmt="o", color="#0d6e75", capsize=3, markersize=5)
        ax.axvline(0, color="#586672", lw=1)
        ax.axvline(.5, color="#a14f22", ls="--", lw=1)
        ax.set_yticks(y, list(names.values()))
        ax.set_xlabel(f"Paired {metric.upper()} difference (pp)")
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    save(fig, destination, "p3_frozen_primary_effects")


def save(fig, destination, name):
    fig.savefig(destination / f"{name}.pdf", metadata={"Creator": "Matplotlib", "CreationDate": None})
    fig.savefig(destination / f"{name}.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    finite_step(args.tables, args.output)
    holdout(args.tables, args.output)


if __name__ == "__main__":
    main()
