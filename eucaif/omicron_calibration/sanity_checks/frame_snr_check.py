"""Run 4: the optimal SNR actually present in a SAGE frame, against the one injections.csv records.

For a glitch injected into real strain, the SAGE frame is the original strain plus the glitch, so their difference is
the glitch alone, exactly as written. Its optimal SNR against the stretch's ASD is

    rho^2 = 4 * sum_f |D(f)|^2 / S(f) * df,

with D the Fourier transform of the difference, S = ASD^2 the median Welch PSD of the original stretch (as
make_injections.py's read_stretch computes it), and the sum from F_LOW up to Nyquist. If the injection is right,
rho / optimal_snr is about 1.

Run on ldas-osg in the igwn environment, from any folder (it writes frame_snr_check.csv there):

    python ~/sage/eucaif/omicron_calibration/sanity_checks/frame_snr_check.py O3_H1 O3_V1 --chunks 0 1 2
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from gwpy.timeseries import TimeSeries

RUN = Path("/scratch/melissa.lopez/calibration/run4_real")
STRETCH = 124  # s, as make_injections.py
F_LOW = 10.0  # Hz, a choice: the lowest frequency Omicron searches (omicron_production.ini)
CLASSES = ["Ringdown", "Blip", "KoiFish", "SineGaussian"]


def optimal_snr(glitch: TimeSeries, original: TimeSeries) -> float:
    """Return the optimal SNR of ``glitch`` against the median Welch ASD of ``original``."""
    asd = original.asd(fftlength=4, overlap=2, method="median", window="hann")
    dt = glitch.dt.value
    spectrum = np.fft.rfft(glitch.value) * dt
    frequencies = np.fft.rfftfreq(len(glitch), dt)
    psd = np.interp(frequencies, asd.frequencies.value, asd.value) ** 2
    in_band = frequencies >= F_LOW
    df = frequencies[1] - frequencies[0]
    return float(np.sqrt(4 * np.sum(np.abs(spectrum[in_band]) ** 2 / psd[in_band]) * df))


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
        # plain arrays: LIGO frames carry the unit 'h' (astropy reads hours), SAGE's none, so gwpy won't subtract
        difference = injected.value - original.value.astype(injected.dtype)
        glitch = TimeSeries(difference, t0=injected.t0, sample_rate=injected.sample_rate)
        # where the difference is: it should be only around the glitch's time
        peak_time = float(glitch.times.value[np.argmax(np.abs(glitch.value))])
        rows.append(dict(set=set_name, chunk=chunk, cls=injection.cls, gps=injection.gps,
                         recorded=injection.optimal_snr, measured=optimal_snr(glitch, original),
                         peak_offset=peak_time - injection.gps, f0=getattr(injection, "f0", np.nan),
                         original_dtype=str(original.dtype), injected_dtype=str(injected.dtype)))
    return rows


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
    table.to_csv("frame_snr_check.csv", index=False)
    print(table.groupby(["set", "cls"]).agg(n=("ratio", "size"), ratio_median=("ratio", "median"),
                                            ratio_min=("ratio", "min"), ratio_max=("ratio", "max"),
                                            peak_offset_median=("peak_offset", "median")).round(3).to_string())
    print("dtypes (original, injected):", table[["original_dtype", "injected_dtype"]].drop_duplicates().values.tolist())
    print("one row per glitch in frame_snr_check.csv")


if __name__ == "__main__":
    main()
