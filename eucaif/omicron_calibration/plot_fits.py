"""Plot Omicron SNR / optimal SNR against optimal SNR, one panel per class, with the fits of match_triggers.py.

Each panel shows the median ratio per optimal-SNR bin (with its 16-84 % range), the power law of calibration.json
(Omicron SNR = a * optimal SNR**b, so the ratio is a * optimal SNR**(b - 1)), and k_bar, the class's ratio: the mean
of the bin medians from SNR 12 up, where noise no longer pushes the faint glitches up. Given matched.csv, every found
glitch is drawn too.

Usage, from the SAGE repo root:
    python eucaif/omicron_calibration/plot_fits.py results/calibration.json --matched results/matched.csv \
        --out results/fits.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # after choosing the backend
import numpy as np
import pandas as pd

SNR_FROM = 12.0  # optimal SNR above which the ratio is taken as the class's k_bar
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
PIPELINE_COLOURS = ("cornflowerblue", "darkorange")  # Omicron, sgnax (plot_snr.py, fit_ratio.py)
# SciencePlots 2.2.2's science.mplstyle with misc/no-latex.mplstyle (its colour cycle and figure size are not used)
SCIENCE_STYLE = {
    "xtick.direction": "in", "xtick.major.size": 3, "xtick.major.width": 0.5, "xtick.minor.size": 1.5,
    "xtick.minor.width": 0.5, "xtick.minor.visible": True, "xtick.top": True,
    "ytick.direction": "in", "ytick.major.size": 3, "ytick.major.width": 0.5, "ytick.minor.size": 1.5,
    "ytick.minor.width": 0.5, "ytick.minor.visible": True, "ytick.right": True,
    "axes.linewidth": 0.5, "grid.linewidth": 0.5, "lines.linewidth": 1.0, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    "text.usetex": False, "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.grid": False, "font.size": 9,  # not SciencePlots': gwpy's import turns the grid on; one size for all text
}


def class_k_bar(bins: list) -> float:
    """Return the mean of the median ratios of the bins starting at SNR_FROM or above."""
    return float(np.mean([b["ratio_median"] for b in bins if b["optimal_snr"][0] >= SNR_FROM and b["ratio_median"]]))


def panel(axis, name: str, summary: dict, matched) -> None:
    """Draw one class."""
    low, high = summary["bins"][0]["optimal_snr"][0], summary["bins"][-1]["optimal_snr"][1]
    axis.axvspan(low, SNR_FROM, color="#f3f3f3", lw=0)
    axis.axhline(1.0, color=MUTED, lw=1, ls="--")
    if matched is not None:
        rows = matched[(matched["cls"] == name) & matched["omicron_snr"].notna()]
        axis.scatter(rows["optimal_snr"], rows["omicron_snr"] / rows["optimal_snr"], s=4, color="#b5b5b5", lw=0)
    centres, medians, errors = [], [], [[], []]
    for b in summary["bins"]:
        if b["ratio_median"] is None:
            continue
        centres.append(np.sqrt(b["optimal_snr"][0] * b["optimal_snr"][1]))
        medians.append(b["ratio_median"])
        spread = b.get("ratio_16_84") or [b["ratio_median"]] * 2
        errors[0].append(b["ratio_median"] - spread[0])
        errors[1].append(spread[1] - b["ratio_median"])
    snr = np.geomspace(low, high, 100)
    fit = summary["power_law"]
    axis.plot(snr, fit["a"] * snr ** (fit["b"] - 1), color=ORANGE, lw=2)
    k_bar = class_k_bar(summary["bins"])
    axis.plot([SNR_FROM, high], [k_bar, k_bar], color=INK, lw=2)
    axis.errorbar(centres, medians, yerr=errors, fmt="o", ms=6, color=BLUE, mec="white", mew=1.5, elinewidth=1,
                  capsize=0, zorder=3)
    axis.set_title(f"{name}   $\\bar k$ = {k_bar:.2f}", fontsize=10, color=INK, loc="left")
    axis.text(0.97, 0.05, f"power law {fit['a']:.2f} x$^{{{fit['b']:.2f}}}$", transform=axis.transAxes,
              ha="right", fontsize=8, color=MUTED)


def main() -> None:
    """Write the figure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("calibration", help="calibration.json of match_triggers.py")
    parser.add_argument("--matched", help="matched.csv of match_triggers.py, to draw every found glitch")
    parser.add_argument("--x-label", default="optimal SNR (SAGE)",
                        help="e.g. 'target Omicron SNR' for match_triggers.py --reference omicron_snr_target")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    summary = json.loads(Path(args.calibration).read_text())
    matched = pd.read_csv(args.matched) if args.matched else None
    names = sorted(summary, key=lambda name: -class_k_bar(summary[name]["bins"]))

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True, sharey=True)
    for axis, name in zip(axes.flat, names):
        panel(axis, name, summary[name], matched)
        axis.set_xscale("log")
        axis.set_xticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"])
        axis.set_ylim((0.3, 1.25) if matched is None else (0.0, 1.6))  # all the glitches, outliers too
        axis.grid(color=GRID, lw=0.6)
        axis.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color("#bbbbbb")
    for axis in axes[1]:
        axis.set_xlabel(args.x_label, fontsize=9, color=INK)
    for axis in axes[:, 0]:
        axis.set_ylabel(f"Omicron SNR / {args.x_label.split(' (')[0]}", fontsize=9, color=INK)

    handles = [
        plt.Line2D([], [], color=BLUE, marker="o", ls="", ms=6, label="median per SNR bin (16-84 %)"),
        plt.Line2D([], [], color=ORANGE, lw=2, label="power-law fit, all found glitches"),
        plt.Line2D([], [], color=INK, lw=2, label=f"$\\bar k$: mean of the medians above SNR {SNR_FROM:g}"),
        plt.Line2D([], [], color=MUTED, lw=1, ls="--", label="Omicron = optimal (the bound)"),
        plt.Rectangle((0, 0), 1, 1, color="#f3f3f3", label="faint: noise pushes the ratio up"),
    ]
    if matched is not None:
        handles.insert(0, plt.Line2D([], [], color="#b5b5b5", marker="o", ls="", ms=3, label="each found glitch"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
