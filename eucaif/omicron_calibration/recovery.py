"""
Injection recovery, one figure per class, after Figs. 4 and 5 of the sgnax paper (arXiv:2608.09804, Sec. V.1-V.2),
from match_triggers.py's matched.csv (Omicron's or sgnax's triggers: --pipeline only names them). Given two
matched.csv of the same injections (Omicron's and sgnax's), it overlays them in the same six panels: the first in
blue, the second in orange.

For glitch i, rho_i is the optimal SNR it was injected at, rho_hat_i the SNR of the loudest trigger within the
matching window, f_i the generator's frequency (below) and f_hat_i the trigger's. Six panels:
  (a) rho_hat against rho, log-log: the identity, rho +- sqrt(rho) (the spread of a matched filter's SNR, whose
      noise has unit variance per quadrature), the class's k_bar rho (README.md, Section 5, step 3) and the threshold;
  (b) f_hat against f, with +-20 % bands;
  (c) the (rho, f) plane: found glitches (dots), and those missed although rho is above the threshold (crosses), with
      the line rho = threshold; as in the paper, glitches with rho below the threshold are left out. Near the line,
      a glitch with k_bar rho below the threshold is often missed: that is the class's k_bar, not a failure;
  (d) the fractional SNR error rho_hat / rho - 1 against rho, with k_bar - 1;
  (e) the fractional frequency error f_hat / f - 1 against f, clipped at +-1 with the clipped ones counted;
  (f) the time residual t_hat - t, log counts.

The generator's frequency: f0 for sine_gaussian, ringdown and antiglitch_glitch (for Antiglitch, the centre of
the bump in strain: whitened, the peak moves up, so expect f_hat > f), fringe_frequency for scattered_light_arch
(the arch's top). gaussian_blip and white_noise_burst have none: their frequency panels are left empty.

Usage, from the SAGE repo root:
    python eucaif/omicron_calibration/recovery.py results_omicron/matched.csv --pipeline Omicron \
        --out-dir results_omicron/recovery
    python eucaif/omicron_calibration/recovery.py results_omicron/matched.csv results_sgnax/matched.csv \\
        --pipeline Omicron sgnax --out-dir results_compare
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # after choosing the backend
import numpy as np
import pandas as pd

SNR_FROM = 12.0  # optimal SNR above which the ratio is k_bar (match_triggers.py, plot_fits.py)
FREQUENCY_COLUMNS = ("f0", "fringe_frequency")  # the generator's frequency, first one present
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def class_ratio(rows: pd.DataFrame) -> float:
    """Return k_bar: the mean of the median rho_hat / rho in the bins from SNR_FROM up (match_triggers.py's bins)."""
    found = rows[rows["omicron_snr"].notna() & (rows["optimal_snr"] >= SNR_FROM)]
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


def line_colour(series: list, colour: str) -> str:
    """The colour of a pipeline's k_bar line: black for one pipeline, its own colour when two are overlaid."""
    return INK if len(series) == 1 else colour


def snr_panel(axis, series: list, threshold: float) -> None:
    """(a) rho_hat against rho."""
    rho_all = series[0][1]["optimal_snr"]
    line = np.geomspace(rho_all.min(), rho_all.max(), 100)
    axis.plot(line, line, color=MUTED, lw=1, ls="--", label="identity")
    for sign in (-1, 1):
        axis.plot(line, line + sign * np.sqrt(line), color=MUTED, lw=0.8, ls=":",
                  label="$\\rho \\pm \\sqrt{\\rho}$" if sign > 0 else None)
    for name, rows, colour in series:
        found = rows["omicron_snr"].notna()
        k_bar = class_ratio(rows)
        axis.scatter(rows["optimal_snr"][found], rows["omicron_snr"][found], s=6, color=colour, lw=0, alpha=0.6)
        axis.plot(line, k_bar * line, color=line_colour(series, colour), lw=1.5,
                  label=f"{name}: $\\bar k\\rho$, $\\bar k$ = {k_bar:.2f}")
    axis.axhline(threshold, color=INK, lw=1, ls="-.", label=f"threshold {threshold:g}")
    axis.set(xscale="log", yscale="log")
    axis.legend(fontsize=7, frameon=False, loc="upper left")
    style(axis, "injected optimal SNR $\\rho$", "SNR $\\hat\\rho$", "(a) SNR")


def snr_error_panel(axis, series: list) -> None:
    """(d) the fractional SNR error rho_hat / rho - 1."""
    for _, rows, colour in series:
        found = rows["omicron_snr"].notna()
        rho, rho_hat = rows["optimal_snr"][found], rows["omicron_snr"][found]
        axis.scatter(rho, rho_hat / rho - 1, s=6, color=colour, lw=0, alpha=0.6)
        axis.axhline(class_ratio(rows) - 1, color=line_colour(series, colour), lw=1.5)
    axis.axhline(0, color=MUTED, lw=1, ls="--")
    axis.set(xscale="log", ylim=(-1, 1))
    style(axis, "injected optimal SNR $\\rho$", "$\\hat\\rho/\\rho - 1$", "(d) fractional SNR error")


def no_frequency(axes) -> None:
    """Leave the frequency panels empty, for a class with no generator frequency."""
    for axis, title in zip(axes, ("(b) frequency", "(c) found and missed", "(e) fractional frequency error")):
        axis.text(0.5, 0.5, "no injected frequency\nfor this class", ha="center", va="center", color=MUTED,
                  transform=axis.transAxes, fontsize=9)
        style(axis, "", "", title)
        axis.set_xticks([])
        axis.set_yticks([])


def frequency_panel(axis, series: list, frequency: np.ndarray) -> None:
    """(b) f_hat against f."""
    line = np.geomspace(np.nanmin(frequency), np.nanmax(frequency), 50)
    for _, rows, colour in series:
        found = rows["omicron_snr"].notna().to_numpy()
        axis.scatter(frequency[found], rows["trigger_frequency"].to_numpy(dtype=float)[found], s=6, color=colour,
                     lw=0, alpha=0.6)
    axis.plot(line, line, color=MUTED, lw=1, ls="--")
    for factor in (0.8, 1.2):
        axis.plot(line, factor * line, color=MUTED, lw=0.8, ls=":")
    axis.set(xscale="log", yscale="log")
    style(axis, "injected frequency f (Hz)", "trigger frequency $\\hat f$ (Hz)", "(b) frequency")


def found_missed_panel(axis, series: list, frequency: np.ndarray, threshold: float) -> None:
    """(c) found (dots) and missed (crosses) in the (rho, f) plane, for rho >= threshold."""
    for name, rows, colour in series:
        found = rows["omicron_snr"].notna().to_numpy()
        recoverable = (rows["optimal_snr"] >= threshold).to_numpy()
        missed = recoverable & ~found
        prefix = f"{name}: " if len(series) > 1 else ""
        axis.scatter(rows["optimal_snr"][found & recoverable], frequency[found & recoverable], s=6, color=colour,
                     lw=0, alpha=0.6, label=f"{prefix}{int((found & recoverable).sum())} found")
        axis.scatter(rows["optimal_snr"][missed], frequency[missed], s=24, color=colour, marker="x", lw=1.2,
                     label=f"{prefix}{int(missed.sum())} missed" + ("" if prefix else f" although $\\rho \\geq$ {threshold:g}"))
    # glitches left of this line are left out, as in the sgnax paper: the same threshold as panel (a)
    axis.axvline(threshold, color=INK, lw=1, ls="-.", label=f"threshold {threshold:g}")
    axis.set(xscale="log", yscale="log")
    axis.legend(fontsize=7, frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), borderaxespad=0.2)
    style(axis, "injected optimal SNR $\\rho$", "injected frequency f (Hz)", "(c) found and missed")


def frequency_error_panel(axis, series: list, frequency: np.ndarray) -> None:
    """(e) the fractional frequency error f_hat / f - 1, clipped at +-1."""
    clipped_counts = []
    for name, rows, colour in series:
        found = rows["omicron_snr"].notna().to_numpy()
        error = rows["trigger_frequency"].to_numpy(dtype=float)[found] / frequency[found] - 1
        axis.scatter(frequency[found], np.clip(error, -1, 1), s=6, color=colour, lw=0, alpha=0.6)
        clipped_counts.append(f"{name} {int((np.abs(error) > 1).sum())}" if len(series) > 1
                              else str(int((np.abs(error) > 1).sum())))
    for level in (-0.2, 0.2):
        axis.axhline(level, color=MUTED, lw=0.8, ls=":")
    axis.axhline(0, color=MUTED, lw=1, ls="--")
    axis.set(xscale="log", ylim=(-1.05, 1.05))
    axis.text(0.98, 0.04, f"{', '.join(clipped_counts)} beyond $\\pm$1, clipped", transform=axis.transAxes,
              ha="right", fontsize=7, color=MUTED)
    style(axis, "injected frequency f (Hz)", "$\\hat f / f - 1$", "(e) fractional frequency error")


def time_panel(axis, series: list) -> None:
    """(f) the trigger time minus the injection time: bars for one pipeline, outlines when overlaid."""
    residuals = [(rows["trigger_time"] - rows["gps"])[rows["omicron_snr"].notna()].to_numpy() for _, rows, _ in series]
    spread = max([0.25] + [np.abs(residual).max() for residual in residuals if len(residual)])
    edges = np.linspace(-spread, spread, 101)
    for (name, _, colour), residual in zip(series, residuals):
        median = f"median {np.median(residual) * 1e3:.1f} ms" if len(residual) else "none found"
        label = f"{name}: {median}" if len(series) > 1 else median
        if len(series) == 1:
            axis.hist(residual, bins=edges, color=colour, edgecolor="white", lw=0.3, label=label)
        else:
            axis.hist(residual, bins=edges, histtype="step", color=colour, lw=1.5, label=label)
    axis.set(yscale="log")
    axis.legend(fontsize=7, frameon=False, loc="upper right")
    style(axis, "$\\hat t - t$ (s)", "count", "(f) time residual")


def figure(path: Path, name: str, series: list, threshold: float, label: str = "") -> None:
    """Write one class's six panels; series holds (pipeline, rows, colour), one or two of them."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4))
    snr_panel(axes[0, 0], series, threshold)
    snr_error_panel(axes[1, 0], series)
    frequency = injected_frequency(series[0][1])
    if frequency is None:
        no_frequency((axes[0, 1], axes[0, 2], axes[1, 1]))
    else:
        frequency_panel(axes[0, 1], series, frequency)
        found_missed_panel(axes[0, 2], series, frequency, threshold)
        frequency_error_panel(axes[1, 1], series, frequency)
    time_panel(axes[1, 2], series)
    matched = ", ".join(f"{pipeline} {int(rows['omicron_snr'].notna().sum())}" for pipeline, rows, _ in series)
    fig.suptitle(f"{label}{name}: of {len(series[0][1])} injections, matched by {matched}", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"wrote {path}")


def read_matched(paths: list) -> list:
    """Read each matched.csv, sorted by injection time; overlaid files must hold the same injections."""
    tables = [pd.read_csv(path).sort_values("gps").reset_index(drop=True) for path in paths]
    for table in tables[1:]:
        if len(table) != len(tables[0]) or not np.allclose(table["gps"], tables[0]["gps"]):
            raise ValueError("overlaid matched.csv must hold the same injections (same frames, same gps)")
    return tables


def main() -> None:
    """Write one figure per class."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("matched", nargs="+", help="matched.csv of match_triggers.py; two to overlay them")
    parser.add_argument("--pipeline", nargs="+", default=["Omicron"], help="the triggers' names, one per file")
    parser.add_argument("--threshold", type=float, default=5.0, help="the searches' SNR threshold")
    parser.add_argument("--classes", nargs="*", help="default: every class")
    parser.add_argument("--label", default="", help="prefix of the titles, e.g. 'toy (simulated): '")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    if len(args.matched) > 2 or len(args.pipeline) != len(args.matched):
        parser.error("give one or two matched.csv and one --pipeline name per file")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = read_matched(args.matched)
    stem = "recovery_" + "_".join(args.pipeline) if len(tables) > 1 else "recovery"
    for name in args.classes or sorted(tables[0]["cls"].unique()):
        series = [(pipeline, table[table["cls"] == name], colour)
                  for pipeline, table, colour in zip(args.pipeline, tables, (BLUE, ORANGE))]
        figure(out / f"{stem}_{name}.png", name, series, args.threshold, args.label)


if __name__ == "__main__":
    main()
