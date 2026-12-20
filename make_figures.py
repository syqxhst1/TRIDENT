"""Rebuild Figure 3 and export its source data using saved results only."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, ScalarFormatter

from make_tables import coverage, darcy_changes


ROOT = Path(__file__).resolve().parent
SENSORS = (25, 50, 100, 200)
FIXED = 50
COLORS = {45: "tab:purple", 190: "tab:cyan", 765: "tab:green"}


def write_points(path, advection, darcy):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel", "dataset", "supervision", "train_fields", "sensors",
                         "method", "change_pct"])
        for position, count in enumerate(sorted(advection)):
            series = advection[count]
            for supervision in ("full", "sparse"):
                writer.writerow(["left", "darcy2d", supervision, count, FIXED,
                                 "co-trained", darcy[supervision][position]])
            for index, sensors in enumerate(SENSORS):
                for method in ("co-trained", "null-space", "refinement"):
                    if method == "co-trained" and sensors != FIXED:
                        continue
                    panel = "left" if method == "co-trained" else "both" if sensors == FIXED else "right"
                    writer.writerow([panel, "adv1d", "full", count, sensors, method,
                                     series[method][index]])


def draw(path, advection, darcy):
    counts = sorted(advection)
    index = SENSORS.index(FIXED)
    changes = {method: [advection[count][method][index] for count in counts]
               for method in ("co-trained", "null-space", "refinement")}
    style = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
             "axes.labelsize": 10, "axes.titlesize": 10, "axes.linewidth": 0.65,
             "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
             "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.markersize": 4.5,
             "legend.handlelength": 1.7, "legend.handletextpad": 0.35}
    with plt.rc_context(style):
        figure = plt.figure(figsize=(7.05, 2.9))
        grid = figure.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[1.1, 1],
                                   left=.085, right=.985, bottom=.17, top=.91,
                                   wspace=.19, hspace=.12)
        upper = figure.add_subplot(grid[0, 0])
        lower = figure.add_subplot(grid[1, 0], sharex=upper)
        right = figure.add_subplot(grid[:, 1])
        for axis in (upper, lower, right):
            axis.grid(axis="y", color="0.91", linewidth=.5)
            axis.set_axisbelow(True)
            axis.set_xscale("log")
            axis.set_xticks(SENSORS if axis == right else counts)
            axis.xaxis.set_major_formatter(ScalarFormatter())
            axis.tick_params(axis="x", which="minor", bottom=False)
            axis.margins(x=.06)
        for axis in (lower, right):
            axis.axhline(0, color="0.2", linewidth=.65)
            axis.yaxis.set_minor_locator(AutoMinorLocator(2))

        upper.set_title(f"Effect vs. supervision ({FIXED} sensors)", loc="left", pad=4)
        upper.set_yscale("log")
        upper.set_yticks([50, 100, 200, 500, 1000, 2000])
        upper.yaxis.set_major_formatter(ScalarFormatter())
        upper.set_ylim(30, 3200)
        upper.spines["bottom"].set_visible(False)
        upper.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        upper.plot(counts, darcy["full"], "o--", color="tab:red", alpha=.65, linewidth=1,
                   label="Darcy, co-trained")
        upper.plot(counts, darcy["sparse"], "s--", color="tab:orange", alpha=.85, linewidth=1,
                   label="Darcy, co-trained (sparse sup.)")
        upper.plot(counts, changes["co-trained"], "^-", color="tab:red", linewidth=1.35)
        upper.annotate(f'Advection, co-trained: {changes["co-trained"][-1]:+.0f}%',
                       (counts[-1], changes["co-trained"][-1]), xytext=(-2, 6),
                       textcoords="offset points", ha="right", va="bottom", fontsize=8, color="tab:red")
        upper.legend(loc="lower right", borderaxespad=.25, labelspacing=.16)
        for axis, height in ((upper, 0), (lower, 1)):
            axis.plot([0], [height], marker=[(-1, -.45), (1, .45)], markersize=6,
                      transform=axis.transAxes, color="black", clip_on=False)

        lower.plot(counts, changes["null-space"], "v-", color="tab:blue",
                   label="Advection, null-space", linewidth=1.55)
        lower.plot(counts, changes["refinement"], "D-", color="tab:green",
                   label="Advection, refinement", linewidth=1.65)
        lower.set_ylim(-30, 10)
        lower.set_xlabel("Number of training fields, $N$")
        lower.legend(loc="lower right", borderaxespad=.25, labelspacing=.16)
        figure.text(.016, .54, "Change from physics (%)", va="center", ha="center",
                    rotation="vertical", fontsize=10)

        right.set_title("Solid: inference-time; dashed: weights", loc="left", pad=4)
        for count in counts:
            right.plot(SENSORS, advection[count]["refinement"], "o-", color=COLORS[count],
                       label=f"$N = {count}$", linewidth=1.6)
            right.plot(SENSORS, advection[count]["null-space"], "x--", color=COLORS[count],
                       alpha=.78, linewidth=1)
        best = min(counts, key=lambda count: advection[count]["refinement"][-1])
        value = advection[best]["refinement"][-1]
        right.annotate(f"{value:.0f}%".replace("-", "\N{MINUS SIGN}"), (SENSORS[-1], value),
                       xytext=(-6, 0), textcoords="offset points", ha="right", va="center",
                       fontsize=8, color=COLORS[best])
        right.set_ylim(-36, 18)
        right.set_xlabel("Number of sensors, $S$")
        right.set_ylabel("Change from physics (%)")
        right.legend(loc="upper left", ncol=3, columnspacing=.8, borderaxespad=.15)
        figure.savefig(path, dpi=400, bbox_inches="tight", pad_inches=.035)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "generated")
    args = parser.parse_args()
    advection = coverage(args.results)
    darcy = darcy_changes(args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    write_points(args.out / "coverage_law.csv", advection, darcy)
    draw(args.out / "coverage_law.png", advection, darcy)
    print(f"Wrote {args.out / 'coverage_law.png'} and {args.out / 'coverage_law.csv'}")


if __name__ == "__main__":
    main()
