"""
Omicron and sgnax on the same injections, one figure per class, from the two matched.csv of match_triggers.py
(run on the same frames, so an injection has the same gps in both).

For glitch i, rho_i is its optimal SNR and rho_hat_i the SNR of the loudest trigger within its window, from each
pipeline (the column is called omicron_snr in both files). Six panels, Omicron in blue and sgnax in orange:
  (a) the ratio rho_hat / rho against rho: every found glitch, the median per SNR bin with its 16th-84th
      percentiles, and each pipeline's r (the mean of the medians from SNR 12, Omicron_calibration.md, step 3);
  (b) rho_hat of sgnax against rho_hat of Omicron, glitch by glitch, for those both found: on the identity if the
      two measure the same SNR (same tiles and estimator, Omicron_calibration.md, "sgnax, Omicron's successor");
  (c) the share found per SNR bin, with the threshold;
  (d) the fractional frequency error f_hat / f - 1, clipped at +-1 (empty for classes with no generator frequency);
  (e) the time residual t_hat - t, log counts;
  (f) who found what, for glitches with rho >= threshold: both, only Omicron, only sgnax, neither.

Usage, from the SAGE repo root:
    python eucaif/omicron_calibration/compare_pipelines.py results_omicron/matched.csv results_sgnax/matched.csv \
        --out-dir results_compare
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # after choosing the backend
import numpy as np
import pandas as pd

from match_triggers import SNR_EDGES
from recovery import BLUE, INK, MUTED, ORANGE, class_ratio, injected_frequency, style

SNR = "omicron_snr"  # match_triggers.py's name for the trigger's SNR, whichever pipeline made it
NAMES = ("Omicron", "sgnax")
COLOURS = (BLUE, ORANGE)


def binned_ratio(rows: pd.DataFrame):
    """Bin centres, and the median and 16th/84th percentiles of rho_hat / rho per SNR bin."""
    found = rows[rows[SNR].notna()]
    ratio = found[SNR] / found["optimal_snr"]
    centres, medians, lows, highs = [], [], [], []
    for low, high in zip(SNR_EDGES[:-1], SNR_EDGES[1:]):
        in_bin = ratio[(found["optimal_snr"] >= low) & (found["optimal_snr"] < high)]
        if len(in_bin) >= 3:
            centres.append(np.sqrt(low * high))
            medians.append(in_bin.median())
            lows.append(in_bin.quantile(0.16))
            highs.append(in_bin.quantile(0.84))
    return np.array(centres), np.array(medians), np.array(lows), np.array(highs)


def ratio_panel(axis, both: tuple) -> None:
    """(a) rho_hat / rho against rho, both pipelines."""
    for rows, name, colour in zip(both, NAMES, COLOURS):
        found = rows[SNR].notna()
        axis.scatter(rows["optimal_snr"][found], (rows[SNR] / rows["optimal_snr"])[found], s=4, color=colour, lw=0,
                     alpha=0.25)
        centres, medians, lows, highs = binned_ratio(rows)
        axis.fill_between(centres, lows, highs, color=colour, alpha=0.2, lw=0)
        axis.plot(centres, medians, color=colour, lw=2, marker="o", ms=4,
                  label=f"{name}: r = {class_ratio(rows):.2f}")
    axis.axhline(1, color=MUTED, lw=1, ls="--")
    axis.set(xscale="log", ylim=(0, 1.5))
    axis.legend(fontsize=7, frameon=False, loc="lower right")
    style(axis, "injected optimal SNR $\\rho$", "$\\hat\\rho / \\rho$", "(a) SNR ratio, median and 16-84 %")


def snr_snr_panel(axis, both: tuple) -> None:
    """(b) sgnax's rho_hat against Omicron's, for the glitches both found."""
    omicron, sgnax = both
    common = omicron[SNR].notna() & sgnax[SNR].notna()
    x, y = omicron[SNR][common], sgnax[SNR][common]
    axis.scatter(x, y, s=6, color=INK, lw=0, alpha=0.5)
    if common.any():
        line = np.geomspace(min(x.min(), y.min()), max(x.max(), y.max()), 100)
        axis.plot(line, line, color=MUTED, lw=1, ls="--", label="identity")
        axis.text(0.98, 0.04, f"median sgnax / Omicron = {np.median(y / x):.3f}\n{int(common.sum())} glitches",
                  transform=axis.transAxes, ha="right", fontsize=7, color=MUTED)
        axis.legend(fontsize=7, frameon=False, loc="upper left")
    axis.set(xscale="log", yscale="log")
    style(axis, "Omicron SNR $\\hat\\rho$", "sgnax SNR $\\hat\\rho$", "(b) the same glitch in both")


def found_panel(axis, both: tuple, threshold: float) -> None:
    """(c) the share found per SNR bin."""
    edges = np.array(SNR_EDGES)
    centres = np.sqrt(edges[:-1] * edges[1:])
    for rows, name, colour in zip(both, NAMES, COLOURS):
        bins = np.digitize(rows["optimal_snr"], edges[1:-1])
        found = rows[SNR].notna().to_numpy()
        share = [found[bins == k].mean() if (bins == k).any() else np.nan for k in range(len(centres))]
        axis.plot(centres, share, color=colour, lw=2, marker="o", ms=4, label=name)
    axis.axvline(threshold, color=INK, lw=1, ls=":", label=f"threshold {threshold:g}")
    axis.set(xscale="log", ylim=(0, 1.05))
    axis.legend(fontsize=7, frameon=False, loc="lower right")
    style(axis, "injected optimal SNR $\\rho$", "share found", "(c) found")


def frequency_panel(axis, both: tuple) -> None:
    """(d) the fractional frequency error, both pipelines."""
    frequency = injected_frequency(both[0])
    if frequency is None:
        axis.text(0.5, 0.5, "no injected frequency\nfor this class", ha="center", va="center", color=MUTED,
                  transform=axis.transAxes, fontsize=9)
        axis.set_xticks([])
        axis.set_yticks([])
        style(axis, "", "", "(d) fractional frequency error")
        return
    edges = np.linspace(-1, 1, 81)
    for rows, name, colour in zip(both, NAMES, COLOURS):
        found = rows[SNR].notna().to_numpy()
        error = np.clip(rows["trigger_frequency"].to_numpy()[found] / frequency[found] - 1, -1, 1)
        axis.hist(error, bins=edges, histtype="step", color=colour, lw=1.5,
                  label=f"{name}: median {np.median(error):+.3f}")
    axis.axvline(0, color=MUTED, lw=1, ls="--")
    axis.legend(fontsize=7, frameon=False, loc="upper left")
    style(axis, "$\\hat f / f - 1$ (clipped at $\\pm$1)", "count", "(d) fractional frequency error")


def time_panel(axis, both: tuple) -> None:
    """(e) the time residual, both pipelines."""
    residuals = [(rows["trigger_time"] - rows["gps"])[rows[SNR].notna()].to_numpy() for rows in both]
    spread = max([0.05] + [np.abs(r).max() for r in residuals if len(r)])
    edges = np.linspace(-spread, spread, 101)
    for residual, name, colour in zip(residuals, NAMES, COLOURS):
        median = f"median {np.median(residual) * 1e3:+.1f} ms" if len(residual) else "none"
        axis.hist(residual, bins=edges, histtype="step", color=colour, lw=1.5, label=f"{name}: {median}")
    axis.set(yscale="log")
    axis.legend(fontsize=7, frameon=False, loc="upper left")
    style(axis, "$\\hat t - t$ (s)", "count", "(e) time residual")


def agreement_panel(axis, both: tuple, threshold: float) -> None:
    """(f) who found the glitches with rho >= threshold."""
    loud = (both[0]["optimal_snr"] >= threshold).to_numpy()
    in_omicron = both[0][SNR].notna().to_numpy()[loud]
    in_sgnax = both[1][SNR].notna().to_numpy()[loud]
    counts = [(in_omicron & in_sgnax).sum(), (in_omicron & ~in_sgnax).sum(), (~in_omicron & in_sgnax).sum(),
              (~in_omicron & ~in_sgnax).sum()]
    labels = ["both", "only Omicron", "only sgnax", "neither"]
    bars = axis.barh(labels, counts, color=[INK, BLUE, ORANGE, MUTED], height=0.6)
    for bar, count in zip(bars, counts):
        axis.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {count}", va="center", fontsize=8,
                  color=INK)
    axis.invert_yaxis()
    style(axis, f"glitches with $\\rho \\geq$ {threshold:g}", "", "(f) who found it")
    axis.grid(False)


def figure(path: Path, name: str, both: tuple, threshold: float, label: str) -> None:
    """Write one class's six panels."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4))
    ratio_panel(axes[0, 0], both)
    snr_snr_panel(axes[0, 1], both)
    found_panel(axes[0, 2], both, threshold)
    frequency_panel(axes[1, 0], both)
    time_panel(axes[1, 1], both)
    agreement_panel(axes[1, 2], both, threshold)
    fig.suptitle(f"{label}{name}: Omicron and sgnax on the same {len(both[0])} injections", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    """Write one figure per class."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("omicron", help="matched.csv of Omicron's triggers")
    parser.add_argument("sgnax", help="matched.csv of sgnax's triggers, on the same injections")
    parser.add_argument("--threshold", type=float, default=5.0, help="the SNR threshold of both searches")
    parser.add_argument("--classes", nargs="*", help="default: every class")
    parser.add_argument("--label", default="", help="prefix of the titles, e.g. 'toy (simulated): '")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    omicron = pd.read_csv(args.omicron).sort_values("gps").reset_index(drop=True)
    sgnax = pd.read_csv(args.sgnax).sort_values("gps").reset_index(drop=True)
    if not np.allclose(omicron["gps"], sgnax["gps"]):
        raise ValueError("the two matched.csv must hold the same injections (same gps)")
    for name in args.classes or sorted(omicron["cls"].unique()):
        of_class = omicron["cls"] == name
        both = (omicron[of_class], sgnax[of_class])
        figure(out / f"compare_{name}.png", name, both, args.threshold, args.label)


if __name__ == "__main__":
    main()
