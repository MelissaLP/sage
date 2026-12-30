"""
An example of the calibration data (README Section 2): one frame made by make_injections.py, as the run makes them,
shown as its whitened strain over the whole frame and as a Q-scan around each glitch.

The frame is real output of the run's code: L1's O3 noise at 16384 Hz, one glitch of each class every 16 s, each cut
below 10 Hz and scaled to its optimal SNR. To make every shape visible, the example is made with all SNRs at 30
(``--snr-range 30 30``); in the run they are log-uniform on 5-200.

The strain is whitened as the pipelines do it, with the ASD estimated from the frame itself (median Welch average,
4 s segments), after resampling to 4096 Hz, which keeps everything up to the Q-scans' 1000 Hz. The Q-scans are
gwpy's (Q 4-64, energy normalised by its median), over the class's glitch duration (at least 1 s).

Usage, from the SAGE repo root:
    python eucaif/omicron_calibration/make_injections.py --config eucaif/omicron_calibration/sage_v2_calibration.yaml \
        --asd eucaif/v2/asd/aligo_O3actual_L1.txt --per-class 1 --frame-duration 256 --margin 16 --f-low 10 \
        --snr-range 30 30 --format hdf5 --out-dir example
    python eucaif/omicron_calibration/plot_data_example.py example --out docs/_static/omicron_snr/data_example.png
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # after choosing the backend
import numpy as np
import pandas as pd
import yaml
from gwpy.timeseries import TimeSeries
from matplotlib.legend_handler import HandlerLine2D
from plot_fits import INK, SCIENCE_STYLE

PLOT_RATE = 4096.0  # Hz: enough for Q-scans up to 1 kHz, and 4 times less to whiten and transform
F_LOW = 10.0  # Hz: the run's --f-low, and the bottom of the Q-scans
ENERGY_MAX = 25.0  # top of the colour scale (normalised energy), as plot_snr.py
COLUMNS = 2
DEFAULT_CONFIG = "eucaif/omicron_calibration/sage_v2_calibration.yaml"


def whitened_frame(folder: Path) -> TimeSeries:
    """Read the example's single frame, resample it to PLOT_RATE and whiten it with its own ASD."""
    frames = sorted((folder / "frames").glob("*"))
    if len(frames) != 1:
        raise ValueError(f"Expected one frame in {folder / 'frames'}, found {len(frames)}")
    if frames[0].suffix == ".hdf5":
        strain = TimeSeries.read(str(frames[0]), format="hdf5")
    else:
        strain = TimeSeries.read(str(frames[0]), "L1:SAGE-INJ_STRAIN")
    strain = strain.resample(PLOT_RATE)
    # the ASD from the frame itself, as Omicron estimates it from its data; the median is not pulled up by the glitches
    asd = strain.asd(fftlength=4, overlap=2, method="median")
    return strain.whiten(asd=asd)


def frame_panel(axis, white: TimeSeries, injections: pd.DataFrame) -> None:
    """Draw the whitened strain over the frame, with each injection's class above it."""
    start = white.t0.value
    axis.plot(white.times.value - start, white.value, color=INK, lw=0.3, rasterized=True)
    top = 1.05 * np.abs(white.value).max()
    for _, row in injections.iterrows():
        axis.text(row.gps - start, top, row.cls, rotation=60, ha="left", va="bottom", fontsize=6)
    axis.set(xlim=(0, white.duration.value), ylim=(-top, top), xlabel="Time in the frame (s)",
             ylabel="Whitened strain")


def qscan_panel(axis, white: TimeSeries, row, duration: float):
    """Draw the Q-scan around one injection over its class's duration; return the image for the colour bar."""
    half = max(duration / 2, 0.5)
    piece = white.crop(row.gps - half - 8, row.gps + half + 8)  # margins for the transform's edges
    scan = piece.q_transform(whiten=False, qrange=(4, 64), frange=(F_LOW, 1000), logf=True,
                             outseg=(row.gps - half, row.gps + half))
    image = axis.pcolormesh(scan.times.value - row.gps, scan.frequencies.value, scan.value.T, vmin=0,
                            vmax=ENERGY_MAX, cmap="viridis", rasterized=True)
    axis.set(yscale="log", xlim=(-half, half))
    axis.set_yticks([10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1000"])
    label = plt.Line2D([], [], lw=0, label=f"{row.cls}, $\\rho$ = {row.optimal_snr:.0f}")
    axis.legend(handles=[label], loc="upper right", handlelength=0, handletextpad=0, frameon=True, facecolor="white",
                framealpha=0.85, edgecolor="none", handler_map={plt.Line2D: HandlerLine2D()})
    return image


def figure(white: TimeSeries, injections: pd.DataFrame, durations: dict, path: Path) -> None:
    """Write the frame on top and one Q-scan per injection below, with one colour bar."""
    plt.rcParams.update(SCIENCE_STYLE)
    rows = math.ceil(len(injections) / COLUMNS)
    fig = plt.figure(figsize=(10, 2.2 + 1.7 * rows))
    grid = fig.add_gridspec(rows + 1, COLUMNS, height_ratios=[1.6] + [1] * rows)
    frame_panel(fig.add_subplot(grid[0, :]), white, injections)
    axes = []
    for number, (_, row) in enumerate(injections.iterrows()):
        axis = fig.add_subplot(grid[1 + number // COLUMNS, number % COLUMNS])
        image = qscan_panel(axis, white, row, durations[row.cls])
        axis.set_ylabel("Frequency (Hz)" if number % COLUMNS == 0 else "")
        axes.append(axis)
    for axis in axes[-COLUMNS:]:
        axis.set_xlabel("Time from the injection (s)")
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    bar = fig.add_axes((0.94, 0.08, 0.012, 0.6))
    fig.colorbar(image, cax=bar).set_label("Normalised energy")
    fig.savefig(path, dpi=130)


def main() -> None:
    """Write the figure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="make_injections.py's --out-dir, with one frame")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="the population, for each class's duration")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    durations = {}
    for name, spec in config["classes"].items():
        durations[name] = float(spec["duration"])
    injections = pd.read_csv(args.folder / "injections.csv").sort_values("gps")
    white = whitened_frame(args.folder)
    figure(white, injections, durations, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
