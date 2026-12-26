"""Q-transforms of run-4 glitches as injected, and as they would be with an upper frequency limit on SAGE's SNR.

SAGE scales a glitch g so that its optimal SNR over 10 Hz .. Nyquist equals the target rho. In LIGO's C00 strain the
PSD is small at high frequency, so a glitch's little content there can carry most of rho and the part at f0 ends up
faint. With the SNR computed only up to F_MAX, the same target gives the glitch

    g_limited = g * rho / rho(10 Hz .. F_MAX),

a factor of at least 1. For each example the figure shows the original strain, the SAGE frame (original + g) and
original + g_limited, whitened and Q-transformed, and prints the factor. Needs frame_snr_check.py's
frame_snr_check.csv in the current folder; saves limit_qscan.png there.

    python limit_qscan.py --set O3_H1 --f-max 2048
"""

import argparse

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gwpy.timeseries import TimeSeries

from common import ANALYSED, RUN, STRETCH

matplotlib.use("Agg")
F_LOW = 10.0  # Hz, as frame_snr_check.py
Q_RANGE = (4, 64)
F_RANGE = (10, 8000)  # Hz: up to near Nyquist, so content at kHz shows
ENERGY_MAX = 25
HALF_WINDOW = 0.5  # s shown on each side of the glitch


def band_snr(glitch: np.ndarray, original: TimeSeries, f_max: float) -> float:
    """Return the optimal SNR of ``glitch`` from F_LOW to ``f_max`` against the median Welch ASD of ``original``."""
    # as make_injections.py: the ASD of the frame's first ANALYSED s
    start = original.t0.value
    asd = original.crop(start, start + ANALYSED).asd(fftlength=4, overlap=2, method="median", window="hann")
    dt = original.dt.value
    spectrum = np.fft.rfft(glitch) * dt
    frequencies = np.fft.rfftfreq(len(glitch), dt)
    psd = np.interp(frequencies, asd.frequencies.value, asd.value) ** 2
    in_band = (frequencies >= F_LOW) & (frequencies <= f_max)
    df = frequencies[1] - frequencies[0]
    return float(np.sqrt(np.sum(4 * np.abs(spectrum[in_band]) ** 2 / psd[in_band]) * df))


def read_example(set_name: str, chunk: int, gps: float) -> tuple:
    """Return the original strain (float64) and the SAGE frame of the stretch holding ``gps``."""
    set_dir = RUN / set_name
    ifo = set_name.split("_")[1]
    gaps = pd.read_csv(set_dir / "gaps" / f"gaps_chunk_{chunk}.csv")
    gap = gaps[(gaps["start"] <= gps) & (gps < gaps["start"] + STRETCH)].iloc[0]
    start = int(gap["start"])
    sage_path = set_dir / f"chunk_{chunk}" / "frames" / f"{ifo[0]}-{ifo}_SAGE-{start}-{STRETCH}.gwf"
    injected = TimeSeries.read(str(sage_path), f"{ifo}:SAGE-INJ_STRAIN")
    # float32 strain (Virgo's) makes the PSD underflow to 0: float64, as make_injections.py's read_stretch
    original = TimeSeries.read(gap["frames"].split(";"), gap["channel"], start=start, end=start + STRETCH)
    return original.astype("float64"), injected


def choose_examples(table: pd.DataFrame, set_name: str) -> pd.DataFrame:
    """Return two Ringdowns and two Blips with most SNR at high frequency, and one Blip with least, as a control."""
    rows = table[table["set"] == set_name]
    ringdowns = rows[rows["cls"] == "Ringdown"].nlargest(2, "high_fraction")
    blips = rows[rows["cls"] == "Blip"]
    return pd.concat([ringdowns, blips.nlargest(2, "high_fraction"), blips.nsmallest(1, "high_fraction")])


def draw(axis: plt.Axes, data: TimeSeries, gps: float, title: str) -> None:
    """Draw the whitened Q-transform of ``data`` around ``gps``."""
    qscan = data.q_transform(qrange=Q_RANGE, frange=F_RANGE, outseg=(gps - HALF_WINDOW, gps + HALF_WINDOW))
    axis.imshow(qscan.value.T, origin="lower", aspect="auto", vmin=0, vmax=ENERGY_MAX,
                extent=[-HALF_WINDOW, HALF_WINDOW, F_RANGE[0], F_RANGE[1]])
    axis.set_yscale("log")
    axis.set_title(title, fontsize=9)


def main() -> None:
    """Draw one row per example: original, as injected, with the frequency limit."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", default="O3_H1")
    parser.add_argument("--f-max", type=float, default=2048.0,
                        help="Hz, a choice: trencadis' Nyquist frequency (4096 Hz sampling)")
    args = parser.parse_args()
    examples = choose_examples(pd.read_csv("frame_snr_check.csv"), args.set)
    figure, axes = plt.subplots(len(examples), 3, figsize=(15, 3.2 * len(examples)), squeeze=False)
    for row, example in enumerate(examples.itertuples()):
        original, injected = read_example(args.set, int(example.chunk), float(example.gps))
        glitch = injected.value - original.value
        factor = example.measured / band_snr(glitch, original, args.f_max)
        limited = TimeSeries(original.value + factor * glitch, t0=original.t0, sample_rate=original.sample_rate)
        label = f"{example.cls}, SNR {example.measured:.0f}, {100 * example.high_fraction:.0f} % above 1 kHz"
        print(f"{label}: factor {factor:.1f}")
        draw(axes[row, 0], original, example.gps, f"original strain ({example.cls} at 0)")
        draw(axes[row, 1], injected, example.gps, f"as injected: {label}")
        draw(axes[row, 2], limited, example.gps, f"SNR up to {args.f_max:.0f} Hz: glitch x {factor:.1f}")
        axes[row, 0].set_ylabel("frequency [Hz]")
    for column in range(3):
        axes[-1, column].set_xlabel("time from the glitch [s]")
    figure.tight_layout()
    figure.savefig("limit_qscan.png", dpi=80)
    print("saved limit_qscan.png")


if __name__ == "__main__":
    main()
