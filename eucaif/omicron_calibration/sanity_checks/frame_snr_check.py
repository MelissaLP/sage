"""Run 4: the optimal SNR actually present in a SAGE frame, against the one injections.csv records.

For a glitch injected into real strain, the SAGE frame is the original strain plus the glitch, so their difference is
the glitch alone, exactly as written. Its optimal SNR against the stretch's ASD is

    rho^2 = 4 * sum_f |D(f)|^2 / S(f) * df,

with D the Fourier transform of the difference, S = ASD^2 the median Welch PSD of the original stretch (as
make_injections.py's read_stretch computes it), and the sum from F_LOW up to Nyquist. If the injection is right,
rho / optimal_snr is about 1. Also: the fraction of rho^2 above HIGH_FREQUENCY, and Omicron's SNR from
prelim_match.py's matched.csv, to see whether Omicron's ratio falls where the glitch's SNR sits at high frequency.

Run on ldas-osg in the igwn environment, from any folder (it writes frame_snr_check.csv there):

    python ~/sage/eucaif/omicron_calibration/sanity_checks/frame_snr_check.py O3_H1 O3_V1 --chunks 0 1 2
"""

import argparse

import numpy as np
import pandas as pd
from gwpy.timeseries import TimeSeries

from common import ANALYSED, PRELIM, RUN, STRETCH

F_LOW = 10.0  # Hz, a choice: the lowest frequency Omicron searches (omicron_production.ini)
CLASSES = ["Ringdown", "Blip", "KoiFish", "SineGaussian"]
HIGH_FREQUENCY = 1000.0  # Hz, a choice: well above every class's f0 (at most 260 Hz), so what is above is not the f0 tile
FRACTION_EDGES = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]


def optimal_snr(glitch: TimeSeries, original: TimeSeries) -> tuple:
    """Return the optimal SNR of ``glitch`` against the median Welch ASD of ``original``, the fraction of its square
    above HIGH_FREQUENCY, and the frequency below which half of it lies."""
    # as make_injections.py: the ASD of the frame's first ANALYSED s
    start = original.t0.value
    asd = original.crop(start, start + ANALYSED).asd(fftlength=4, overlap=2, method="median", window="hann")
    dt = glitch.dt.value
    spectrum = np.fft.rfft(glitch.value) * dt
    frequencies = np.fft.rfftfreq(len(glitch), dt)
    psd = np.interp(frequencies, asd.frequencies.value, asd.value) ** 2
    in_band = frequencies >= F_LOW
    df = frequencies[1] - frequencies[0]
    contributions = 4 * np.abs(spectrum[in_band]) ** 2 / psd[in_band] * df
    high = frequencies[in_band] >= HIGH_FREQUENCY
    total = float(np.sum(contributions))
    half = int(np.searchsorted(np.cumsum(contributions), total / 2))
    return float(np.sqrt(total)), float(np.sum(contributions[high]) / total), float(frequencies[in_band][half])


def check_chunk(set_name: str, chunk: int) -> list:
    """Return one row per glitch of CLASSES in one chunk: recorded and measured SNR, where the glitch's power is."""
    set_dir = RUN / set_name
    ifo = set_name.split("_")[1]
    gaps = pd.read_csv(set_dir / "gaps" / f"gaps_chunk_{chunk}.csv")
    injections = pd.read_csv(set_dir / f"chunk_{chunk}" / f"injections_{chunk}.csv")
    rows = []
    for injection in injections[injections["cls"].isin(CLASSES)].itertuples():
        gap = gaps.iloc[int(injection.frame)]
        start = int(gap.start)
        sage_path = set_dir / f"chunk_{chunk}" / "frames" / f"{ifo[0]}-{ifo}_SAGE-{start}-{STRETCH}.gwf"
        injected = TimeSeries.read(str(sage_path), f"{ifo}:SAGE-INJ_STRAIN")
        original = TimeSeries.read(gap.frames.split(";"), gap.channel, start=start, end=start + STRETCH)
        # float32 strain (Virgo's) makes the PSD underflow to 0: float64, as make_injections.py's read_stretch
        original = original.astype("float64")
        # plain arrays: LIGO frames carry the unit 'h' (astropy reads hours), SAGE's none, so gwpy won't subtract
        difference = injected.value - original.value
        glitch = TimeSeries(difference, t0=injected.t0, sample_rate=injected.sample_rate)
        # where the difference is: it should be only around the glitch's time
        peak_time = float(glitch.times.value[np.argmax(np.abs(glitch.value))])
        measured, high_fraction, half_frequency = optimal_snr(glitch, original)
        rows.append(dict(set=set_name, chunk=chunk, cls=injection.cls, gps=injection.gps,
                         recorded=injection.optimal_snr, measured=measured, high_fraction=high_fraction,
                         half_frequency=half_frequency,
                         peak_offset=peak_time - injection.gps, f0=getattr(injection, "f0", np.nan),
                         original_dtype=str(original.dtype), injected_dtype=str(injected.dtype)))
    return rows


def add_omicron(table: pd.DataFrame) -> pd.DataFrame:
    """Add Omicron's SNR from matched.csv (0 where Omicron found nothing) and its ratio to the SNR in the frame.

    A glitch missing from matched.csv (its chunk had no Omicron output yet, or its stretch left science mode) gets
    NaN, so it is left out of the table instead of counting as missed."""
    parts = []
    for set_name, rows in table.groupby("set"):
        matched = pd.read_csv(PRELIM / set_name / "results_omicron/matched.csv")[["gps", "omicron_snr"]]
        matched["omicron_snr"] = matched["omicron_snr"].fillna(0)
        parts.append(pd.merge_asof(rows.sort_values("gps"), matched.sort_values("gps"), on="gps", tolerance=0.01,
                                   direction="nearest"))
    table = pd.concat(parts, ignore_index=True)
    table["omicron_ratio"] = table["omicron_snr"] / table["measured"]
    return table


def main() -> None:
    """Measure the SNR in the frames of the chosen sets and chunks and print a summary per class."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sets", nargs="+")
    parser.add_argument("--chunks", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()
    rows = []
    for set_name in args.sets:
        for chunk in args.chunks:
            rows += check_chunk(set_name, chunk)
    table = pd.DataFrame(rows)
    table["ratio"] = table["measured"] / table["recorded"]
    table = add_omicron(table)
    table.to_csv("frame_snr_check.csv", index=False)
    print(table.groupby(["set", "cls"]).agg(n=("ratio", "size"), ratio_median=("ratio", "median"),
                                            ratio_min=("ratio", "min"), ratio_max=("ratio", "max"),
                                            peak_offset_median=("peak_offset", "median"),
                                            high_fraction_median=("high_fraction", "median"),
                                            half_frequency_median=("half_frequency", "median")).round(3).to_string())
    print("\nOmicron SNR / SNR in the frame, by the fraction of rho^2 above "
          f"{HIGH_FREQUENCY:.0f} Hz (missed: 0; chunks without Omicron output left out):")
    table["fraction_bin"] = pd.cut(table["high_fraction"], FRACTION_EDGES, include_lowest=True)
    print(table.groupby(["set", "cls", "fraction_bin"], observed=True).agg(
        n=("omicron_ratio", "size"), omicron_ratio=("omicron_ratio", "median")).round(2).to_string())
    print("dtypes (original, injected):", table[["original_dtype", "injected_dtype"]].drop_duplicates().values.tolist())
    print("one row per glitch in frame_snr_check.csv")


if __name__ == "__main__":
    main()
