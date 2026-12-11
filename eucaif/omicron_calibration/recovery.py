"""
Injection recovery, one figure per class, after Figs. 4 and 5 of the sgnax paper (arXiv:2608.09804, Sec. V.1-V.2),
from match_triggers.py's matched.csv (Omicron's or sgnax's triggers: --pipeline only names them).

For glitch i, rho_i is the optimal SNR it was injected at, rho_hat_i the SNR of the loudest trigger within the
matching window, f_i the generator's frequency (below) and f_hat_i the trigger's. Six panels:
  (a) rho_hat against rho, log-log: the identity, rho +- sqrt(rho) (the spread of a matched filter's SNR, whose
      noise has unit variance per quadrature), the class's r rho (Omicron_calibration.md, step 3) and the threshold;
  (b) f_hat against f, with +-20 % bands;
  (c) the (rho, f) plane: found glitches, and those missed although rho r is above the threshold (orange), with
      the line rho = threshold / r;
      as in the paper, glitches with rho r below the threshold are left out, since no search can be asked to find
      them (the paper leaves out rho < threshold: for a sine-Gaussian r ~ 1);
  (d) the fractional SNR error rho_hat / rho - 1 against rho, with r - 1;
  (e) the fractional frequency error f_hat / f - 1 against f, clipped at +-1 with the clipped ones counted;
  (f) the time residual t_hat - t, log counts.

The generator's frequency: f0 for sine_gaussian, ringdown and antiglitch_glitch (for Antiglitch, the centre of
the bump in strain: whitened, the peak moves up, so expect f_hat > f), fringe_frequency for scattered_light_arch
(the arch's top). gaussian_blip and white_noise_burst have none: their frequency panels are left empty.

Usage, from the SAGE repo root:
    python eucaif/omicron_calibration/recovery.py results_omicron/matched.csv --pipeline Omicron \
        --out-dir results_omicron/recovery
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # after choosing the backend
import numpy as np
import pandas as pd

R_FROM = 12.0  # optimal SNR above which the ratio is r (match_triggers.py, plot_fits.py)
FREQUENCY_COLUMNS = ("f0", "fringe_frequency")  # the generator's frequency, first one present
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def class_ratio(rows: pd.DataFrame) -> float:
    """Return r: the mean of the median rho_hat / rho in the bins from R_FROM up (match_triggers.py's bins)."""
    found = rows[rows["omicron_snr"].notna() & (rows["optimal_snr"] >= R_FROM)]
    edges = (12.0, 20.0, 40.0, 80.0, 200.0)
    medians = []
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = found[(found["optimal_snr"] >= low) & (found["optimal_snr"] < high)]
        if len(in_bin):
            medians.append(float((in_bin["omicron_snr"] / in_bin["optimal_snr"]).median()))
    return float(np.mean(medians)) if medians else float("nan")


def injected_frequency(rows: pd.DataFrame):
    """Return the generator's frequency of each glitch, or None if its class has none."""
    for column in FREQUENCY_COLUMNS:
        if column in rows and rows[column].notna().any():
            return rows[column].to_numpy(dtype=float)
    return None


def style(axis, xlabel: str, ylabel: str, title: str) -> None:
    """Thin grey axes, a grid and the panel's title."""
    axis.set_xlabel(xlabel, fontsize=9, color=INK)
    axis.set_ylabel(ylabel, fontsize=9, color=INK)
    axis.set_title(title, fontsize=10, color=INK, loc="left")
    axis.grid(color=GRID, lw=0.6)
    axis.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def snr_panels(axes, rows: pd.DataFrame, r: float, threshold: float, pipeline: str) -> None:
    """(a) rho_hat against rho and (d) its fractional error."""
    found = rows["omicron_snr"].notna()
    rho, rho_hat = rows["optimal_snr"][found], rows["omicron_snr"][found]
    line = np.geomspace(rows["optimal_snr"].min(), rows["optimal_snr"].max(), 100)
    axes[0].scatter(rho, rho_hat, s=6, color=BLUE, lw=0, alpha=0.6)
    axes[0].plot(line, line, color=MUTED, lw=1, ls="--", label="identity")
    for sign in (-1, 1):
        axes[0].plot(line, line + sign * np.sqrt(line), color=MUTED, lw=0.8, ls=":",
                     label="$\\rho \\pm \\sqrt{\\rho}$" if sign > 0 else None)
    axes[0].plot(line, r * line, color=INK, lw=1.5, label=f"$r\\rho$, r = {r:.2f}")
    axes[0].axhline(threshold, color=ORANGE, lw=1, label=f"threshold {threshold:g}")
    axes[0].set(xscale="log", yscale="log")
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    style(axes[0], "injected optimal SNR $\\rho$", f"{pipeline} SNR $\\hat\\rho$", "(a) SNR")

    axes[1].scatter(rho, rho_hat / rho - 1, s=6, color=BLUE, lw=0, alpha=0.6)
    axes[1].axhline(0, color=MUTED, lw=1, ls="--")
    axes[1].axhline(r - 1, color=INK, lw=1.5)
    axes[1].set(xscale="log", ylim=(-1, 1))
    style(axes[1], "injected optimal SNR $\\rho$", "$\\hat\\rho/\\rho - 1$", "(d) fractional SNR error")


def frequency_panels(axes, rows: pd.DataFrame, frequency, r: float, threshold: float) -> None:
    """(b) f_hat against f, (c) found and missed in (rho, f), (e) the fractional frequency error."""
    if frequency is None:
        for axis, title in zip(axes, ("(b) frequency", "(c) found and missed", "(e) fractional frequency error")):
            axis.text(0.5, 0.5, "no injected frequency\nfor this class", ha="center", va="center", color=MUTED,
                      transform=axis.transAxes, fontsize=9)
            style(axis, "", "", title)
            axis.set_xticks([])
            axis.set_yticks([])
        return
    found = rows["omicron_snr"].notna().to_numpy()
    f, f_hat = frequency[found], rows["trigger_frequency"].to_numpy(dtype=float)[found]
    line = np.geomspace(np.nanmin(frequency), np.nanmax(frequency), 50)
    axes[0].scatter(f, f_hat, s=6, color=BLUE, lw=0, alpha=0.6)
    axes[0].plot(line, line, color=MUTED, lw=1, ls="--")
    for factor in (0.8, 1.2):
        axes[0].plot(line, factor * line, color=MUTED, lw=0.8, ls=":")
    axes[0].set(xscale="log", yscale="log")
    style(axes[0], "injected frequency f (Hz)", "trigger frequency $\\hat f$ (Hz)", "(b) frequency")

    recoverable = (r * rows["optimal_snr"] >= threshold).to_numpy()
    missed = recoverable & ~found
    axes[1].scatter(rows["optimal_snr"][found & recoverable], frequency[found & recoverable], s=6, color=BLUE, lw=0,
                    alpha=0.6, label=f"{int((found & recoverable).sum())} found")
    axes[1].scatter(rows["optimal_snr"][missed], frequency[missed], s=14, color=ORANGE, lw=0,
                    label=f"{int(missed.sum())} missed although $r\\rho \\geq$ {threshold:g}")
    # glitches left of this line are left out: their r rho is below the threshold
    axes[1].axvline(threshold / r, color=ORANGE, lw=1, label=f"$\\rho$ = threshold / r = {threshold / r:.1f}")
    axes[1].set(xscale="log", yscale="log")
    axes[1].legend(fontsize=7, frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), borderaxespad=0.2)
    style(axes[1], "injected optimal SNR $\\rho$", "injected frequency f (Hz)", "(c) found and missed")

    error = f_hat / f - 1
    clipped = np.abs(error) > 1
    axes[2].scatter(f, np.clip(error, -1, 1), s=6, color=BLUE, lw=0, alpha=0.6)
    for level in (-0.2, 0.2):
        axes[2].axhline(level, color=MUTED, lw=0.8, ls=":")
    axes[2].axhline(0, color=MUTED, lw=1, ls="--")
    axes[2].set(xscale="log", ylim=(-1.05, 1.05))
    axes[2].text(0.98, 0.04, f"{int(clipped.sum())} beyond $\\pm$1, clipped", transform=axes[2].transAxes,
                 ha="right", fontsize=7, color=MUTED)
    style(axes[2], "injected frequency f (Hz)", "$\\hat f / f - 1$", "(e) fractional frequency error")


def time_panel(axis, rows: pd.DataFrame) -> None:
    """(f) the trigger time minus the injection time."""
    found = rows["omicron_snr"].notna()
    residual = (rows["trigger_time"][found] - rows["gps"][found]).to_numpy()
    edges = np.linspace(-0.25, 0.25, 101) if len(residual) == 0 else np.linspace(
        min(-0.25, residual.min()), max(0.25, residual.max()), 101)
    axis.hist(residual, bins=edges, color=BLUE, edgecolor="white", lw=0.3)
    axis.set(yscale="log")
    axis.text(0.98, 0.92, f"median {np.median(residual) * 1e3:.1f} ms" if len(residual) else "",
              transform=axis.transAxes, ha="right", fontsize=7, color=MUTED)
    style(axis, "$\\hat t - t$ (s)", "count", "(f) time residual")


def figure(path: Path, name: str, rows: pd.DataFrame, threshold: float, pipeline: str) -> None:
    """Write one class's six panels."""
    r = class_ratio(rows)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4))
    snr_panels((axes[0, 0], axes[1, 0]), rows, r, threshold, pipeline)
    frequency_panels((axes[0, 1], axes[0, 2], axes[1, 1]), rows, injected_frequency(rows), r, threshold)
    time_panel(axes[1, 2], rows)
    found = rows["omicron_snr"].notna()
    fig.suptitle(f"{pipeline}: {name}, {int(found.sum())} of {len(rows)} injections matched", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    """Write one figure per class."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("matched", help="matched.csv of match_triggers.py")
    parser.add_argument("--pipeline", default="Omicron", help="the triggers' name, for the labels")
    parser.add_argument("--threshold", type=float, default=5.0, help="the search's SNR threshold")
    parser.add_argument("--classes", nargs="*", help="default: every class")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    matched = pd.read_csv(args.matched)
    for name in args.classes or sorted(matched["cls"].unique()):
        figure(out / f"recovery_{name}.png", name, matched[matched["cls"] == name], args.threshold, args.pipeline)


if __name__ == "__main__":
    main()
