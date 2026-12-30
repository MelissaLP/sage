"""
One row per class, for one or two pipelines (e.g. Omicron and sgnax): a Q-scan of an example glitch, the recovered
SNR against the injected one, and the injections found and missed in the plane of the injected SNR and the class's
main parameter.

For glitch i, rho_i is the optimal SNR it was injected at and rho_hat_i the SNR of the loudest trigger in its
matching window (match_triggers.py). Each panel shows every found glitch, (rho_i, rho_hat_i), in log-log, with:
the identity rho_hat = rho (the bound), each pipeline's rho_hat = k_bar rho, where k_bar is the mean of the median
ratios k = rho_hat / rho in the SNR bins above SNR_FROM (plot_fits.py), and the threshold rho_hat = 5. Below SNR_FROM
(shaded) only the glitches that noise lifted above the threshold are found, so the points bend up away from k_bar rho.
Around the identity, rho +- sqrt(rho), the band the sgnax paper draws (arXiv:2608.09804, Fig. 4a; recovery.py's
panel (a)). The y axis starts at the threshold: no trigger is fainter.
When a class has a constant omicron_ratio in --config (a corrected run, e.g. run 3), the SNR panel writes the
correction (k_bar of run 2) in a box in its top-left corner: the glitches were injected at rho / k_bar, so the x
axis is the SNR Omicron should report.

The found panel, as the sgnax paper's Fig. 4c (recovery.py's panel (c)): every injection in the plane of rho and the
class's main parameter (PARAMETERS: the central frequency f0, the arches' fringe frequency, or the duration tau for
the classes with no frequency). Dots: found, in each pipeline's colour, as in the SNR panel; a triangle per pipeline
that missed it (down for the first, up for the second, so that one missed by both shows both), a little transparent
so overlaps show. Every injection has rho >= 5, the threshold, so none is left out. The rows are grouped by that
parameter (ROW_GROUPS: tau, f0, fringe frequency), and within a group ordered by k_bar, highest first.

Style: SciencePlots' "science" with "no-latex" (SCIENCE_STYLE, copied here rather than adding the package): ticks
inside on all four sides with minor ticks, thin axes, serif Computer Modern-like fonts, no legend frames. Each
pipeline's k_bar and its number of missed injections are legends inside the panels. Colours: cornflower blue and dark
orange. The second pipeline is drawn first, with larger points, so the first one's
show on top of it.

On the left of each row, the Q-scan of one example: a glitch drawn from the class in --config (the run's population, so
an example of the class, not one of the injected glitches), injected at optimal SNR EXAMPLE_SNR into white noise at
EXAMPLE_RATE, band-limited above F_LOW as the run's glitches (--f-low 10). The glitches are whitened shapes, so white
noise of unit variance is the whitened detector noise. The Q-scan is gwpy's (Q 4-64, energy normalised by its median),
over the class's glitch duration.

Usage, from the SAGE repo root:
    python eucaif/omicron_calibration/plot_snr.py results_omicron/matched.csv results_sgnax/matched.csv \
        --pipeline Omicron sgnax --out results_compare/snr.png
Run 2's figure (docs/_static/omicron_snr/run2_snr.png): the same with --dpi 120. It needs SAGE (PYTHONPATH=.) and
gwpy, for the examples.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # after choosing the backend
import numpy as np
import pandas as pd
import torch
import yaml
from fit_steps import THRESHOLD
from gwpy.timeseries import TimeSeries
from match_triggers import SNR_EDGES, class_summary
from matplotlib import ticker
from matplotlib.legend_handler import HandlerLine2D
from mpl_toolkits.axes_grid1 import make_axes_locatable
from plot_fits import INK, MUTED, PIPELINE_COLOURS, SCIENCE_STYLE, SNR_FROM, class_k_bar

from sage.data.noise import GlitchInjector, GlitchPopulation

# per pipeline, in the order given: colour, point size and the marker of a missed injection
STYLES = [dict(colour=PIPELINE_COLOURS[0], size=3, missed="v"), dict(colour=PIPELINE_COLOURS[1], size=10, missed="^")]
# the parameter each class is spread along in the found panel, the first the class has, with its axis label
PARAMETERS = [("f0", "Central frequency $f_0$ (Hz)"), ("fringe_frequency", "Fringe frequency (Hz)"),
              ("tau", "Duration $\\tau$ (s)")]
# the rows: grouped by that parameter in this order, and within a group by k_bar, highest first
ROW_GROUPS = ["tau", "f0", "fringe_frequency"]
TICKS = [5, 10, 20, 50, 100, 200]
DEFAULT_CONFIG = "eucaif/omicron_calibration/sage_v2_calibration.yaml"  # run 2's population (launch_all.sh)
EXAMPLE_RATE = 4096.0  # Hz: enough for a Q-scan up to 1 kHz
EXAMPLE_SNR = 30.0  # loud enough to see the shape over the noise
NOISE_DURATION = 16.0  # s: longer than the longest class (ScatteredLightT3, 10.6 s)
F_LOW = 10.0  # Hz: the run's --f-low (glitch_f_low)
ENERGY_MAX = 25.0  # top of the Q-scans' colour scale (normalised energy)


def class_k_bar_of(rows: pd.DataFrame) -> float:
    """Return a class's k_bar from its matched rows (match_triggers.py's bins, plot_fits.py's mean)."""
    return class_k_bar(class_summary(rows.reset_index(drop=True), float("nan"))["bins"])


def snr_panel(axis, name: str, tables: list, labels: list, correction: float | None = None) -> None:
    """Draw one class: every found glitch of each pipeline, its k_bar rho line, the identity and the threshold.

    correction is the class's omicron_ratio in the run's config: each glitch was injected at rho / correction, where
    rho is the x axis (the SNR Omicron should report). It is written in the top-left corner; None writes nothing.
    """
    snr = np.geomspace(SNR_EDGES[0], SNR_EDGES[-1], 100)
    axis.axvspan(SNR_EDGES[0], SNR_FROM, color="#f3f3f3", lw=0)
    axis.plot(snr, snr, color=INK, lw=1, ls="--", zorder=3)
    for sign in (-1, 1):  # drawn above the points, which would hide it in the dense classes
        axis.plot(snr, snr + sign * np.sqrt(snr), color=INK, lw=0.8, ls=":", zorder=3)
    axis.axhline(THRESHOLD, color=MUTED, lw=1, ls="-.")
    lines = []
    for number in reversed(range(len(tables))):  # the first pipeline last, on top
        style = STYLES[number]
        rows = tables[number][tables[number]["cls"] == name]
        found = rows[rows["omicron_snr"].notna()]
        axis.scatter(found["optimal_snr"], found["omicron_snr"], s=style["size"], color=style["colour"], alpha=0.35,
                     lw=0, zorder=1 + 0.1 * (len(tables) - number))
        k_bar = class_k_bar_of(rows)
        axis.plot(snr, k_bar * snr, color=style["colour"], lw=1.6, ls=(0, (1.5, 1.5)), zorder=4)
        lines.append(plt.Line2D([], [], color=style["colour"], lw=1.6, ls=(0, (1.5, 1.5)),
                                label=f"{labels[number]}: $\\bar k$ = {k_bar:.2f}"))
    if correction is not None:
        # top left, above the diagonal, where no glitch is drawn; boxed, to set it apart from the legend's k_bar
        box = dict(boxstyle="square", facecolor="white", edgecolor=INK, lw=0.5)
        axis.text(0.04, 0.95, f"Correction: $\\bar k$ = {correction:.2f}", transform=axis.transAxes, ha="left",
                  va="top", fontsize=9, color=INK, bbox=box)
    # matplotlib's own line handler: gwpy's import replaces it with one that draws lines as thick bars
    axis.legend(handles=lines[::-1], loc="lower right", handlelength=2.5,  # below the diagonal: empty
                handler_map={plt.Line2D: HandlerLine2D()})
    axis.set(xscale="log", yscale="log", xlim=(SNR_EDGES[0], SNR_EDGES[-1]), ylim=(THRESHOLD, 300))
    axis.set_yticks(TICKS, [str(tick) for tick in TICKS])


def class_parameter(rows: pd.DataFrame) -> str:
    """Return the column of the class's main parameter: the first of PARAMETERS that all its injections have."""
    for column, _ in PARAMETERS:
        if rows[column].notna().all():
            return column
    raise ValueError("none of the columns of PARAMETERS is filled for this class")


def found_panel(axis, name: str, tables: list, labels: list) -> str:
    """Draw one class's injections in the (rho, parameter) plane: found and missed by each pipeline.

    Returns the parameter's axis label.
    """
    rows = tables[0][tables[0]["cls"] == name]
    column = class_parameter(rows)
    label = dict(PARAMETERS)[column]
    found = [table.loc[rows.index, "omicron_snr"].notna() for table in tables]  # the tables list the same injections
    markers = []
    for number in reversed(range(len(tables))):  # the first pipeline last, on top, with smaller points
        style = STYLES[number]
        axis.scatter(rows["optimal_snr"][found[number]], rows[column][found[number]], s=style["size"],
                     color=style["colour"], alpha=0.8 if number == 0 else 0.3, lw=0)  # the small ones on top, solid
        missed = ~found[number]
        markers.append(axis.scatter(rows["optimal_snr"][missed], rows[column][missed], s=26, marker=style["missed"],
                                    color=style["colour"], alpha=0.65, edgecolors="white", linewidths=0.4, zorder=3,
                                    label=f"{labels[number]}: {int(missed.sum())} of {len(rows)} missed"))
    # over the points, which fill the panel: a light box keeps it readable
    axis.legend(handles=markers[::-1], loc="best", fontsize=9, frameon=True, facecolor="white", framealpha=0.85,
                edgecolor="none")
    axis.set(xscale="log", yscale="log", xlim=(SNR_EDGES[0], SNR_EDGES[-1]))
    # plain numbers at 1, 2, 3 and 5 of each decade: the default gives 10^-1.52 on tau's short range
    axis.yaxis.set_major_locator(ticker.LogLocator(subs=(1, 2, 3, 5)))
    axis.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    axis.yaxis.set_minor_formatter(ticker.NullFormatter())
    return label


def example_series(config: dict, name: str, seed: int) -> np.ndarray:
    """Return white noise of unit variance with one glitch of the class at EXAMPLE_SNR, centred."""
    population = GlitchPopulation(config, sample_rate=EXAMPLE_RATE, f_low=F_LOW)
    generator = torch.Generator().manual_seed(seed)
    glitch, _ = population.sample(name, 1, generator=generator, dtype=torch.float64)
    samples = int(NOISE_DURATION * EXAMPLE_RATE)
    noise = torch.randn(samples, generator=generator, dtype=torch.float64)
    # one-sided ASD of unit-variance white noise, so the SNR is measured against this noise
    asd = torch.full((samples // 2 + 1,), math.sqrt(2.0 / EXAMPLE_RATE), dtype=torch.float64)
    injector = GlitchInjector(EXAMPLE_RATE, f_low=F_LOW, lowpass_order=None)
    _, injected = injector(torch.zeros(1, 1, samples, dtype=torch.float64), glitch.reshape(1, 1, -1), asd,
                           snr=EXAMPLE_SNR, return_glitch=True)
    return (noise + injected[0, 0]).numpy()


def qscan_panel(axis, name: str, series: np.ndarray, duration: float) -> None:
    """Draw the Q-scan of the centred glitch over its duration, its class and SNR as a legend, and a colour bar."""
    half = max(duration / 2, 0.5)
    data = TimeSeries(series, sample_rate=EXAMPLE_RATE, t0=-NOISE_DURATION / 2)
    scan = data.q_transform(whiten=False, qrange=(4, 64), frange=(F_LOW, 1000), outseg=(-half, half), logf=True)
    image = axis.pcolormesh(scan.times.value, scan.frequencies.value, scan.value.T, vmin=0, vmax=ENERGY_MAX,
                            cmap="viridis", rasterized=True)
    axis.set(yscale="log", xlim=(-half, half))
    axis.set_yticks([10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1000"])
    snr_label = plt.Line2D([], [], lw=0, label=f"{name}, $\\rho$ = {EXAMPLE_SNR:g}")
    axis.legend(handles=[snr_label], loc="upper right", handlelength=0, handletextpad=0, frameon=True,
                facecolor="white", framealpha=0.85, edgecolor="none", handler_map={plt.Line2D: HandlerLine2D()})
    # its own axis carved off the panel's right side, so the panels of every row keep the same width
    bar = make_axes_locatable(axis).append_axes("right", size="3%", pad=0.05)
    plt.colorbar(image, cax=bar).set_label("Normalised energy", fontsize=9)


def style(axis) -> None:
    """The SNR ticks on x, as plain numbers."""
    axis.set_xticks(TICKS, [str(tick) for tick in TICKS])
    axis.xaxis.set_minor_formatter(ticker.NullFormatter())


def constant_correction(settings: dict) -> float | None:
    """Return a class's omicron_ratio if it is one number; None if it has none or a table varying with a parameter."""
    ratio = settings.get("omicron_ratio")
    if isinstance(ratio, (int, float)):
        return float(ratio)
    return None


def main() -> None:
    """Write the figure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("matched", nargs="+", help="matched.csv of match_triggers.py, one per pipeline (at most 2)")
    parser.add_argument("--pipeline", nargs="+", required=True, help="the pipelines' names, in the same order")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="the run's population, for the Q-scan examples")
    parser.add_argument("--seed", type=int, default=0, help="of the examples")
    parser.add_argument("--dpi", type=float, default=150.0, help="of the PNG: 120 keeps the 14-row figure near 3 MB")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    tables = [pd.read_csv(path) for path in args.matched]
    def row_order(name: str) -> tuple:
        rows = tables[0][tables[0]["cls"] == name]
        return ROW_GROUPS.index(class_parameter(rows)), -class_k_bar_of(rows)

    names = sorted(tables[0]["cls"].unique(), key=row_order)
    config = yaml.safe_load(Path(args.config).read_text())
    for settings in config["classes"].values():  # rates are not used here: one detector's numbers
        if isinstance(settings.get("rate"), dict):
            settings["rate"] = next(iter(settings["rate"].values()))

    plt.rcParams.update(SCIENCE_STYLE)
    fig, axes = plt.subplots(len(names), 3, figsize=(13, 2.7 * len(names)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    for number, name in enumerate(names):
        scan_axis, snr_axis, found_axis = axes[number]
        seed = args.seed + list(config["classes"]).index(name)  # per class, so reordering keeps the examples
        qscan_panel(scan_axis, name, example_series(config, name, seed), config["classes"][name]["duration"])
        scan_axis.set_ylabel("Frequency (Hz)", fontsize=9, color=INK)
        snr_panel(snr_axis, name, tables, args.pipeline, constant_correction(config["classes"][name]))
        snr_axis.set_ylabel("Recovered SNR $\\hat\\rho$", fontsize=9, color=INK)
        found_axis.set_ylabel(found_panel(found_axis, name, tables, args.pipeline), fontsize=9, color=INK)
        for axis in (snr_axis, found_axis):
            style(axis)
    axes[-1, 0].set_xlabel("Time (s)", fontsize=9, color=INK)
    for axis in axes[-1, 1:]:
        axis.set_xlabel("Injected optimal SNR $\\rho$", fontsize=9, color=INK)

    handles = [plt.Line2D([], [], color=style["colour"], lw=1.6, ls=(0, (1.5, 1.5)), marker="o", ms=4,
                          label=f"{label}: Found glitches and $\\hat\\rho = \\bar k\\rho$")
               for label, style in zip(args.pipeline, STYLES)]
    handles += [plt.Line2D([], [], color=INK, lw=1, ls="--", label="Bound: $\\hat\\rho = \\rho$"),
                plt.Line2D([], [], color=INK, lw=0.8, ls=":", label="Band: $\\rho \\pm \\sqrt{\\rho}$"),
                plt.Line2D([], [], color=MUTED, lw=1, ls="-.", label=f"Threshold {THRESHOLD:g}"),
                plt.Rectangle((0, 0), 1, 1, color="#f3f3f3",
                              label=f"Below SNR {SNR_FROM:g}: noise lifts the found ones")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9, handlelength=3.5,
               numpoints=1)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / len(names)))
    fig.savefig(args.out, dpi=args.dpi)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
