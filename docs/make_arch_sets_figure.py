"""Figure for sage/data/noise/ANALYTIC_GLITCHES.md, Section 4.2: harmonics against trains of scattered-light arches.

Top row: the instantaneous frequency of each arch, f_k(t) = k f_f |cos(2 pi f_m t)| (the equation, no data).
Bottom row: the Q-transform (gwpy, no whitening) of what scattered_light_arch makes with the same parameters, so the
code can be checked against the equation. Run from the repository root:

    python docs/make_arch_sets_figure.py
"""

import os

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # after choosing the backend
from gwpy.timeseries import TimeSeries

from sage.data.noise.analytic_glitches import scattered_light_arch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_static", "analytic_glitches", "arch_sets.png")
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
FRINGE, PERIOD, SAMPLE_RATE, DURATION = 30.0, 2.0, 1024, 8.0
N_HARMONICS, N_TRAIN = 3, 3
HARMONIC_RATIO = 0.6  # larger than SAGE's default 0.2 so that the unwhitened Q-transform shows every harmonic


def style(axis, title: str, ylabel: str) -> None:
    """Recessive axes and grid, the panel's title on the left."""
    axis.set_title(title, loc="left", fontsize=10, color=INK)
    axis.set_xlabel("time (s)", color=INK2, fontsize=9)
    axis.set_ylabel(ylabel, color=INK2, fontsize=9)
    axis.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def tracks(axis, harmonics: int, train: int, colour: str, title: str) -> None:
    """f_k(t) of every arch, over the train, centred on t = 0."""
    span = train * PERIOD
    t = np.linspace(-span / 2, span / 2, 2000)
    f_m = 1.0 / (2.0 * PERIOD)
    phase_time = t + span / 2 - PERIOD / 2          # each arch's centre at t = (j - (train - 1) / 2) T
    for k in range(1, harmonics + 1):
        f = k * FRINGE * np.abs(np.cos(2 * np.pi * f_m * phase_time))
        axis.plot(t, f, color=colour, lw=2.0, alpha=HARMONIC_RATIO ** (k - 1) if harmonics > 1 else 1.0)
        if k > 1 or harmonics > 1:                    # name each harmonic beside its peak
            axis.text(0.12 * PERIOD, k * FRINGE, f"{k} $f_f$" if k > 1 else "$f_f$", va="bottom", fontsize=8,
                      color=INK2)
    arrow_height = (harmonics + 0.35) * FRINGE          # above the arches, inside the panel
    for j in range(train):
        centre = (j - (train - 1) / 2) * PERIOD
        axis.annotate("", xy=(centre + PERIOD / 2, arrow_height), xytext=(centre - PERIOD / 2, arrow_height),
                      arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.8))
        axis.text(centre, arrow_height + 0.04 * FRINGE * harmonics, "T", ha="center", va="bottom", fontsize=8,
                  color=INK2)
    axis.set(xlim=(-DURATION / 2, DURATION / 2), ylim=(0, (harmonics + 0.6) * FRINGE))
    axis.grid(color=GRID, lw=0.6)
    axis.set_axisbelow(True)
    style(axis, title, "frequency (Hz)")


def qscan(axis, harmonics: int, train: int, title: str) -> None:
    """Q-transform of scattered_light_arch's output, normalised energy."""
    h = scattered_light_arch(1, SAMPLE_RATE, duration=DURATION, fringe_frequency=FRINGE, timeperiod=PERIOD,
                             n_harmonics=harmonics, harmonic_ratio=HARMONIC_RATIO, n_train=train,
                             generator=torch.Generator().manual_seed(0), dtype=torch.float64)[0].numpy()
    series = TimeSeries(h, sample_rate=SAMPLE_RATE, t0=-DURATION / 2)
    qgram = series.q_transform(whiten=False, qrange=(20, 100), frange=(5, (harmonics + 0.6) * FRINGE),
                               outseg=(-DURATION / 2 + 0.25, DURATION / 2 - 0.25), norm=False)
    axis.pcolormesh(qgram.times.value, qgram.frequencies.value, qgram.value.T, cmap="viridis", shading="auto",
                    rasterized=True)
    axis.set(xlim=(-DURATION / 2, DURATION / 2), ylim=(0, (harmonics + 0.6) * FRINGE))
    axis.grid(False)
    style(axis, title, "frequency (Hz)")


def main() -> None:
    """Write the 2 x 2 figure."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), facecolor=SURFACE)
    tracks(axes[0, 0], N_HARMONICS, 1, BLUE, "Harmonics: light scattered k times, $f_k = k f_f |\\cos 2\\pi f_m t|$")
    tracks(axes[0, 1], 1, N_TRAIN, ORANGE, "Train: the surface keeps oscillating, one arch every T")
    qscan(axes[1, 0], N_HARMONICS, 1, "scattered_light_arch(n_harmonics=3), Q-transform")
    qscan(axes[1, 1], 1, N_TRAIN, "scattered_light_arch(n_train=3), Q-transform")
    fig.suptitle(f"Sets of scattered-light arches: $f_f$ = {FRINGE:g} Hz, T = {PERIOD:g} s "
                 f"(harmonic amplitude ratio {HARMONIC_RATIO:g}, for visibility)", x=0.01, ha="left", fontsize=11,
                 color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.5)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
