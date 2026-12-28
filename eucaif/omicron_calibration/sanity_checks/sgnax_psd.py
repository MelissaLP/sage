"""Does sgnax underestimate the noise below ~24 Hz, or does its finer spectrum only resolve narrow lines?

sgnax_tail.py: below 24 Hz in O3 H1, sgnax's SNR of a glitch is up to twice Omicron's. An SNR goes as the integral of
|h(f)|^2 / S(f), so the noise's power spectral density (PSD) S decides it. This compares, on the original strain around
the glitches' gaps (nothing injected), three PSDs:

- "4 s": the median Welch estimate our target SNR uses (make_injections.py: 4 s Hann windows, the first 184 s);
- "16 s": the same estimate with 16 s windows, which resolves lines four times finer;
- "sgnax": sgnax's running PSD when it whitens the glitch (sgn-ligo 0.7.0, transforms/whiten.py): 16 s Hann windows
  every 8 s, the median of the last NUM_MEDIAN spectra, and the geometric mean of those medians.

Printed per band, the median over the stretches of:

- snr 16/4 and snr sgnax/4: how much louder a glitch with equal |h|^2 at every frequency of the band is with that PSD
  than with the 4 s one, sqrt(mean(1 / S) / mean(1 / S_4s)). If 16/4 is as high as sgnax/4, the window length explains
  the difference;
- noise 4, 16 and sgnax: the power of the 16 s of noise at the gap's centre divided by each PSD, the median over the
  band's frequencies, scaled to be 1 for a correct PSD. Above 1 the PSD is too low, so SNRs come out too high; below 1
  it is too high there.

    python sgnax_psd.py /scratch/melissa.lopez/calibration/run6_real/O3_H1
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from gwpy.timeseries import TimeSeries
from scipy import signal
from scipy.special import loggamma

STRETCH = 224  # s per frame, as select_gaps.py
ANALYSED = 184  # s from its start that set the target SNR, as make_injections.py
GLITCH_OFFSET = 152  # s from its start to the gap's centre, as select_gaps.py
SAMPLE_RATE = 1024  # Hz, after downsampling: only low frequencies matter here
WINDOW = 16  # s, sgnax's Hann window (its 32 s FFT is a quarter zeros at each end)
STRIDE = 8  # s between sgnax's windows
NUM_MEDIAN = 7  # spectra in sgnax's running median (nmed)
NUM_AVERAGE = 64  # most medians in its running geometric mean (navg)
BANDS = [(10, 16), (16, 24), (24, 32), (32, 64), (64, 128)]  # Hz


def periodogram(strain: np.ndarray, start: float) -> np.ndarray:
    """Return the one-sided PSD of the WINDOW s of strain from start, with a Hann window."""
    first = int(start * SAMPLE_RATE)
    segment = strain[first : first + WINDOW * SAMPLE_RATE]
    return signal.periodogram(segment, SAMPLE_RATE, window="hann", detrend="constant")[1]


def log_median_bias(num_spectra: int) -> float:
    """Return the log of the median's bias, for the geometric mean of medians of num_spectra spectra (LAL's)."""
    median_bias = 1.0
    for i in range(1, (num_spectra - 1) // 2 + 1):
        median_bias += 1 / (2 * i + 1) - 1 / (2 * i)
    # num_spectra * (loggamma(1 / num_spectra) - log(num_spectra)), as in sgn-ligo's log_median_bias_geometric
    return np.log(median_bias) - num_spectra * (float(loggamma(1 / num_spectra)) - np.log(num_spectra))


def sgnax_psd(strain: np.ndarray, until: float) -> np.ndarray:
    """Return sgnax's running PSD from the windows that start before until (s), as add_psd and get_psd compute it."""
    spectra = []
    mean_log = None
    num_medians = 0
    for start in np.arange(0, until, STRIDE):
        spectra.append(periodogram(strain, start))
        spectra = spectra[-NUM_MEDIAN:]
        num_medians = min(num_medians + 1, NUM_AVERAGE)
        if mean_log is None:
            mean_log = np.log(spectra[0])
            continue
        median = np.sort(spectra, axis=0)[len(spectra) // 2]
        log_median = np.log(median) - log_median_bias(len(spectra))
        mean_log = (mean_log * (num_medians - 1) + log_median) / num_medians
    return np.exp(mean_log + np.euler_gamma)


def welch_psd(strain: np.ndarray, window: int, frequencies: np.ndarray) -> np.ndarray:
    """Return the median Welch PSD of the first ANALYSED s with windows of window s, at the given frequencies."""
    samples = window * SAMPLE_RATE
    grid, psd = signal.welch(strain[: ANALYSED * SAMPLE_RATE], SAMPLE_RATE, window="hann", nperseg=samples,
                             noverlap=samples // 2, average="median")
    return np.interp(frequencies, grid, psd)


def compare_stretch(strain: np.ndarray) -> list:
    """Return one row per band for one stretch of strain."""
    frequencies = np.fft.rfftfreq(WINDOW * SAMPLE_RATE, 1 / SAMPLE_RATE)
    glitch_window = GLITCH_OFFSET - WINDOW / 2
    psds = {
        "4": welch_psd(strain, 4, frequencies),
        "16": welch_psd(strain, 16, frequencies),
        "sgnax": sgnax_psd(strain, glitch_window),
    }
    noise = periodogram(strain, glitch_window)
    rows = []
    for low, high in BANDS:
        band = (frequencies >= low) & (frequencies < high)
        row = {"band": f"{low}-{high} Hz"}
        for name in ("16", "sgnax"):
            row[f"snr {name}/4"] = np.sqrt(np.mean(1 / psds[name][band]) / np.mean(1 / psds["4"][band]))
        for name, psd in psds.items():
            # noise power over its PSD is exponential with mean 1, whose median is ln 2
            row[f"noise {name}"] = np.median(noise[band] / psd[band]) / np.log(2)
        rows.append(row)
    return rows


def read_strain(gap: pd.Series) -> np.ndarray:
    """Return the gap's stretch of original strain, downsampled to SAMPLE_RATE."""
    data = TimeSeries.read(gap["frames"].split(";"), gap["channel"], start=gap["start"], end=gap["start"] + STRETCH)
    samples = data.value.astype("float64")  # V1's float32 would underflow in the PSD
    # the high-pass keeps the huge motion below 5 Hz from leaking; every PSD sees the same strain
    sections = signal.butter(8, 5, "highpass", fs=data.sample_rate.value, output="sos")
    samples = signal.sosfiltfilt(sections, samples)
    factor = int(data.sample_rate.value) // SAMPLE_RATE
    return signal.resample_poly(samples, 1, factor)


def main() -> None:
    """Print the bands' medians over some stretches of one set."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("set_dir", type=Path, help="a set's folder in /scratch, with gaps/gaps_chunk_*.csv")
    parser.add_argument("--stretches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    paths = sorted(args.set_dir.glob("gaps/gaps_chunk_*.csv"))
    if not paths:
        parser.error(f"no gaps/gaps_chunk_*.csv in {args.set_dir}")
    gaps = pd.concat([pd.read_csv(path) for path in paths]).sample(args.stretches, random_state=args.seed)
    rows = []
    for number, (_, gap) in enumerate(gaps.iterrows()):
        rows.extend(compare_stretch(read_strain(gap)))
        print(f"stretch {number + 1}/{len(gaps)}: GPS {gap['start']}", flush=True)
    table = pd.DataFrame(rows).groupby("band", sort=False).median()
    print(f"\n== {args.set_dir.name}, {gaps['channel'].iloc[0]}: median over {len(gaps)} stretches")
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
