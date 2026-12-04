"""Plot the Gaussian variance lost before and at the last Euler step."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.table.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    figures, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True, layout="constrained")
    for ax, direction in zip(axes, (0.04, 25.0)):
        selected = sorted((row for row in rows if float(row["eigenvalue"]) == direction),
                          key=lambda row: int(row["steps"]))
        steps = [int(row["steps"]) for row in selected]
        last = [100 * float(row["posterior_loss"]) for row in selected]
        earlier = [100 * float(row["earlier_step_loss"]) for row in selected]
        overall = [last_loss + earlier_loss for last_loss, earlier_loss in zip(last, earlier)]
        ax.plot(steps, overall, color="#262c34", marker="o", markersize=3, label="Total loss")
        ax.plot(steps, [x if x > 0 else float("nan") for x in earlier],
                color="#007f8e", marker="s", markersize=3, label="Earlier Euler steps")
        ax.plot(steps, last, color="#a75410", marker="^", markersize=3, label="Last-step posterior averaging")
        ax.set(xscale="log", yscale="log", xlabel="Uniform Euler steps", title=fr"Target eigenvalue $\lambda={direction:g}$")
        ax.set_xticks((1, 5, 20, 80, 160), ["1", "5", "20", "80", "160"])
        ax.grid(axis="y", color="#dedede", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Loss (% of target variance)")
    axes[1].legend(frameon=False, loc="lower left", fontsize=7)
    args.output.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figures.savefig(args.output / f"gaussian_stage_losses.{extension}", dpi=200)
    plt.close(figures)


if __name__ == "__main__":
    main()
