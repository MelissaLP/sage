"""Figure for sage/data/noise/ANALYTIC_GLITCHES.md, Section 4.6: gengli's scattered light before and after.

Left: one arch with f_f 20-80 Hz (gengli before 11 December 2026). Right: the full stack of harmonics from the
fundamental, f_f 12-60 Hz, with partial trains (gengli's config from 11 December 2026). Both come from
scattered_light_arch, are whitened with the design ASD above 10 Hz (gengli's cut) and have no noise. Run from the
repository root:

    python docs/make_before_after_figure.py
"""

import os

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # after choosing the backend
from gwpy.timeseries import TimeSeries

from sage.data.noise.analytic_glitches import scattered_light_arch
from sage.data.noise.white_noise import resolve_asd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_static", "analytic_glitches", "before_after.png")
INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"
SAMPLE_RATE, DURATION, F_LOW = 4096, 4.0, 10.0
BEFORE = dict(fringe_frequency=(20.0, 80.0), timeperiod=(1.8, 3.5))
AFTER = dict(fringe_frequency=(12.0, 60.0), timeperiod=(1.8, 3.5), n_harmonics=[0.4, 0.3, 0.2, 0.1],
             harmonic_ratio=0.6, n_train=[0.71, 0.17, 0.12], partial_train=True)
# (seed, index) of a draw of 5: picked by eye so that "after" shows harmonics and a train, at a similar f_f to "before"
BEFORE_DRAW, AFTER_DRAW = (3, 1), (26, 1)


def whitened_draw(config: dict, seed: int, index: int, inverse_asd: np.ndarray) -> tuple:
    """One glitch from scattered_light_arch, whitened by dividing its spectrum by the ASD; and its parameters."""
    waves, params = scattered_light_arch(5, SAMPLE_RATE, duration=DURATION, t0=DURATION / 2,
                                         generator=torch.Generator().manual_seed(seed), dtype=torch.float64,
                                         return_params=True, **config)
    n_out = waves.shape[-1]
    white = np.fft.irfft(np.fft.rfft(waves[index].numpy()) * inverse_asd, n=n_out)
    return white, {key: float(params[key][index]) for key in ("fringe_frequency", "timeperiod", "n_harmonics",
                                                                "n_train")}


def qscan(axis, white: np.ndarray, title: str) -> None:
    """Q amplitude (square root of gwpy's energy), not normalised per row, log frequency."""
    qgram = TimeSeries(white, sample_rate=SAMPLE_RATE, t0=-DURATION / 2).q_transform(
        whiten=False, qrange=(20, 100), frange=(8, 300), outseg=(-1.9, 1.9), norm=False)
    axis.pcolormesh(qgram.times.value, qgram.frequencies.value, np.sqrt(np.clip(qgram.value.T, 0, None)),
                    cmap="viridis", shading="auto", rasterized=True)
    axis.set_yscale("log")
    axis.set_ylim(8, 300)
    axis.grid(False)
    axis.axhline(F_LOW, color="white", lw=0.8, ls="--")
    axis.text(-1.85, F_LOW * 1.06, "10 Hz cut", color="white", fontsize=8)
    axis.set_title(title, loc="left", fontsize=10, color=INK)
    axis.set_xlabel("time (s)", color=INK2, fontsize=9)
    axis.set_ylabel("frequency (Hz)", color=INK2, fontsize=9)
    axis.tick_params(colors=MUTED, labelsize=8)


def label(params: dict) -> str:
    """The drawn parameters, for the panel title."""
    return (f"$f_f$ {params['fringe_frequency']:.1f} Hz, T {params['timeperiod']:.2f} s, "
            f"{params['n_harmonics']:.0f} harmonic(s), train of {params['n_train']:.0f}")


def main() -> None:
    """Write the 1 x 2 figure."""
    freqs = np.fft.rfftfreq(int(SAMPLE_RATE * DURATION), 1 / SAMPLE_RATE)
    asd = resolve_asd("aLIGOZeroDetHighPower", freqs=torch.tensor(freqs), sample_rate=SAMPLE_RATE,
                      dtype=torch.float64).numpy().reshape(-1)
    usable = (freqs >= F_LOW) & np.isfinite(asd) & (asd > 0)
    inverse_asd = np.zeros_like(asd)
    inverse_asd[usable] = 1.0 / asd[usable]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, facecolor=SURFACE)
    white, params = whitened_draw(BEFORE, *BEFORE_DRAW, inverse_asd)
    qscan(axes[0], white, "Before: one arch, $f_f$ 20-80 Hz\n" + label(params))
    white, params = whitened_draw(AFTER, *AFTER_DRAW, inverse_asd)
    qscan(axes[1], white, "After: the stack from the fundamental, $f_f$ 12-60 Hz, partial trains\n" + label(params))
    fig.suptitle("SIMULATED: gengli's ScatteredLight, design ASD, whitened above 10 Hz, no noise; colour per panel",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
