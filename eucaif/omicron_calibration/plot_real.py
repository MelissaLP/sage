"""
Violins of the real-noise calibration: rho_hat / T per class, one panel per set (observing run and detector).

T is the target Omicron SNR of a glitch and rho_hat the SNR of its trigger (summarize_real.py describes the files). If
the correction measured in Gaussian noise holds, each violin is centred on 1. Each violin is split: Omicron left, sgnax
right. The dot is the mean and the line holds the central 95 % of the glitches.

The glitches are those of check_correction.py: found, T >= SNR_FROM (12) and rho_hat / T <= K_MAX / k_bar (above it the
trigger is not the glitch's), with k_bar the class's omicron_ratio in the corrected config. Sets whose MATCH has not run
yet are left out. With --gaussian, the same violins of run 3 (Gaussian noise, L1's O3 spectrum) are drawn in grey behind.

Usage, on ldas-osg, from the SAGE repo root (conda's igwn):

    python eucaif/omicron_calibration/plot_real.py ~/GANs/omicron_calibration/run6_real \\
        --gaussian ~/GANs/omicron_v24_corrected --out ~/real_violins.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # after choosing the backend
import pandas as pd
import yaml

from check_correction import ratios_to_target
from fit_ratio import GRID_GREY, K_MAX, half_violin
from plot_fits import INK, PIPELINE_COLOURS, SCIENCE_STYLE

CONFIG = Path(__file__).parent / "sage_v2_calibration_corrected.yaml"
PIPELINES = {"Omicron": "results_omicron", "sgnax": "results_sgnax"}  # left half, right half


def read_class_ratios() -> dict:
    """Return each class's k_bar, the highest first (the order of the README's other violins)."""
    classes = yaml.safe_load(CONFIG.read_text())["classes"]
    names = sorted(classes, key=lambda name: classes[name]["omicron_ratio"], reverse=True)
    return {name: classes[name]["omicron_ratio"] for name in names}


def draw_run(axis, folder: Path, class_ratios: dict, colours: list, mark_offset: float) -> None:
    """Draw one split violin per class from the matched.csv files of folder."""
    for number, results in enumerate(PIPELINES.values()):
        path = folder / results / "matched.csv"
        if not path.exists():
            print(f"left out: no {path}")
            continue
        matched = pd.read_csv(path)
        side = -1 if number == 0 else 1
        for position, (name, class_ratio) in enumerate(class_ratios.items()):
            rows = matched[matched["cls"] == name]
            ratios = ratios_to_target(rows, K_MAX / class_ratio)[1]
            if len(ratios) < 2:  # no density to draw
                continue
            half_violin(axis, ratios, position, side, colours[number], mark_offset=mark_offset)


def legend_handles(with_gaussian: bool) -> list:
    """Return the legend entries."""
    handles = []
    for label, side, colour in zip(PIPELINES, ("left", "right"), PIPELINE_COLOURS):
        handles.append(matplotlib.patches.Patch(color=colour, alpha=0.3, label=f"{label} ({side})"))
    if with_gaussian:
        handles.append(matplotlib.patches.Patch(color=GRID_GREY, alpha=0.3, label="Gaussian noise (run 3)"))
    handles.append(plt.Line2D([], [], color=GRID_GREY, lw=1.2, marker="o", ms=4.5, label="Mean; central 95 %"))
    handles.append(plt.Line2D([], [], color=INK, lw=0.7, ls="--", label="Target: $\\hat\\rho = T$"))
    return handles


def main() -> None:
    """Write the figure, with one panel per finished set."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="the run's results folder, with one folder per set")
    parser.add_argument("--gaussian", type=Path, help="run 3's folder, with results_omicron/ and results_sgnax/")
    parser.add_argument("--out", type=Path, default=Path("real_violins.png"))
    args = parser.parse_args()
    folders = sorted({path.parent.parent for path in args.run.glob("*/results_*/matched.csv")})
    if not folders:
        parser.error(f"no */results_*/matched.csv in {args.run}")

    class_ratios = read_class_ratios()
    plt.rcParams.update(SCIENCE_STYLE)
    figure, axes = plt.subplots(len(folders), 1, figsize=(13, 3.0 * len(folders) + 1), sharex=True, squeeze=False)
    for axis, folder in zip(axes[:, 0], folders):
        axis.axhline(1.0, color=INK, lw=0.7, ls="--", zorder=0)
        # the grey marks near the centre line and the coloured ones further out, so that they don't overlap
        if args.gaussian:
            draw_run(axis, args.gaussian, class_ratios, [GRID_GREY, GRID_GREY], mark_offset=0.09)
        draw_run(axis, folder, class_ratios, PIPELINE_COLOURS, mark_offset=0.25)
        # up to 2.1 as check_correction.py's before_after.png, so that the two figures compare
        axis.set(xlim=(-0.55, len(class_ratios) - 0.45), ylim=(0.0, 2.1), ylabel="$\\hat\\rho / T$")
        axis.set_title(folder.name.replace("_", " "), loc="left", fontsize=10)
        axis.tick_params(axis="x", which="minor", bottom=False, top=False)
    axes[-1, 0].set_xticks(range(len(class_ratios)), list(class_ratios), rotation=35, ha="right")
    handles = legend_handles(args.gaussian is not None)
    figure.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=9)
    figure.tight_layout(rect=(0, 0, 1, 1 - 0.35 / figure.get_figheight()))
    figure.savefig(args.out, dpi=150)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
