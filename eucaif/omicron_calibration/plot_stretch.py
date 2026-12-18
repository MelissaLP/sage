"""Draw why the correction widens the spread: dividing by k_bar is a stretch of the ratio axis (README, Section 9.1).

With fit_ratio.py's model, a glitch injected at the optimal SNR rho is recovered at rho_hat = kappa rho + n, with
kappa ~ N(k_bar, s_kappa^2) between the glitches of a class and n ~ N(0, 1) the noise. Before the correction rho = T,
so rho_hat / T is centred at k_bar with width s_kappa. After it rho = T / k_bar, so every value is divided by k_bar:
the centre moves to 1 and the width becomes s_kappa / k_bar, while the relative width s_kappa / k_bar is the same.
The figure draws these two normal curves per class with k_bar and s_kappa from ratio_fit.json; the noise term 1 / T is
left out, so that only the stretch shows.

Usage, from the SAGE repo root:
    python eucaif/omicron_calibration/plot_stretch.py results_fit/ratio_fit.json \
        --out docs/_static/omicron_snr/correction_stretch.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # after choosing the backend
import numpy as np
from fit_ratio import GRID_GREY
from plot_fits import INK, PIPELINE_COLOURS, SCIENCE_STYLE

# a compact class, stretched a little, and the arches, stretched by about 2
DEFAULT_CLASSES = ["Blip", "ScatteredLight"]
X_MAX = 1.9


def normal_density(x: np.ndarray, mean: float, sigma: float) -> np.ndarray:
    """Return the density of N(mean, sigma^2) at x."""
    return np.exp(-0.5 * ((x - mean) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def draw_curve(axis: plt.Axes, mean: float, sigma: float, colour: str) -> float:
    """Draw N(mean, sigma^2) filled, with a +-sigma arrow at 60 % of its peak; return the peak's height."""
    x = np.linspace(0, X_MAX, 800)
    density = normal_density(x, mean, sigma)
    axis.fill_between(x, density, color=colour, alpha=0.3, lw=0)
    axis.plot(x, density, color=colour, lw=1.5)
    peak = normal_density(np.array(mean), mean, sigma)
    arrow = dict(arrowstyle="<->", color=colour, lw=1.3)
    axis.annotate("", (mean - sigma, 0.6 * peak), (mean + sigma, 0.6 * peak), arrowprops=arrow)
    return float(peak)


def panel(axis: plt.Axes, name: str, k_bar: float, s_kappa: float) -> None:
    """Draw one class: before at k_bar with width s_kappa, after at 1 with width s_kappa / k_bar."""
    after_sigma = s_kappa / k_bar
    axis.axvline(1.0, color=INK, lw=0.7, ls="--", zorder=0)
    peak_before = draw_curve(axis, k_bar, s_kappa, GRID_GREY)
    peak_after = draw_curve(axis, 1.0, after_sigma, PIPELINE_COLOURS[0])
    axis.text(k_bar, 0.66 * peak_before, f"$\\pm s_\\kappa$ = $\\pm${s_kappa:.2f}", ha="center", va="bottom",
              fontsize=9, color=INK)
    axis.text(1 + after_sigma + 0.03, 0.6 * peak_after, f"$\\pm s_\\kappa/\\bar k$ = $\\pm${after_sigma:.2f}",
              ha="left", va="center", fontsize=9, color=INK)

    # the stretch: every value is divided by k_bar, so k_bar lands on 1
    top = 1.1 * max(peak_before, peak_after)
    axis.annotate("", (1.0, top), (k_bar, top), arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    axis.text(k_bar - 0.02, top, f"$\\div\\,\\bar k$ = $\\div\\,${k_bar:.2f}", ha="right", va="center", fontsize=9,
              color=INK)
    title = f"{name}: relative width $s_\\kappa/\\bar k$ = {s_kappa / k_bar:.0%} before and after"
    axis.set_title(title, fontsize=10, color=INK, loc="left")
    axis.set(xlim=(0, X_MAX), ylim=(0, 1.2 * top))
    axis.set_yticks([])
    axis.tick_params(axis="y", which="minor", left=False, right=False)


def main() -> None:
    """Draw the stretch for the chosen classes with Omicron's run-2 fit."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fit", help="ratio_fit.json of fit_ratio.py on run 2")
    parser.add_argument("--pipeline", default="Omicron", help="whose k_bar and s_kappa to draw")
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    fits = json.loads(Path(args.fit).read_text())[args.pipeline]
    plt.rcParams.update(SCIENCE_STYLE)
    fig, axes = plt.subplots(len(args.classes), 1, figsize=(8, 2.6 * len(args.classes)), sharex=True, squeeze=False)
    for axis, name in zip(axes[:, 0], args.classes):
        # ratio_fit.json keeps the old names: "r" is k_bar and "s_r" is s_kappa
        panel(axis, name, fits[name]["r"], fits[name]["s_r"])

    handles = [
        matplotlib.patches.Patch(color=GRID_GREY, alpha=0.3, label="Before: injected at $\\rho = T$, centred at $\\bar k$"),
        matplotlib.patches.Patch(color=PIPELINE_COLOURS[0], alpha=0.3,
                                 label="After: injected at $\\rho = T/\\bar k$, centred at 1"),
    ]
    axes[0, 0].legend(handles=handles, loc="upper right", fontsize=8.5, frameon=False)
    axes[-1, 0].set_xlabel("$\\hat\\rho / T$")
    fig.tight_layout(pad=0.3)
    fig.savefig(args.out, dpi=150)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
