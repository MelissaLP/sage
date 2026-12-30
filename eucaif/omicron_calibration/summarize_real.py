"""
The real-noise calibration in one table per set and pipeline: does each class's Omicron SNR come out at its target?

launch_real.sh's MATCH nodes write <run>_<ifo>/results_<pipeline>/matched.csv, where ``optimal_snr`` holds the target
Omicron SNR T of every glitch (match_triggers.py --reference omicron_snr_target) and ``omicron_snr`` the SNR rho_hat of
its trigger, empty if none was found. If the correction measured in Gaussian noise holds, the median of rho_hat / T is
1. Per class this prints:

- n and found: the glitches with T >= SNR_FROM, and the share of them found;
- median, +- and 16-84 %: of rho_hat / T for those found. The error is the median's standard error for a normal
  distribution, sqrt(pi / 2) * sigma / sqrt(n), with sigma half the 16-84 % range;
- the median per bin of T. Below ~12 it lies above 1, as only the glitches that noise made louder are found.

Sets whose MATCH has not run yet are left out.

Usage, on ldas-osg, from the SAGE repo root (needs numpy and pandas: conda's igwn):

    python eucaif/omicron_calibration/summarize_real.py ~/GANs/omicron_calibration/run6_real
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SNR_FROM = 12  # as fit_ratio.py: below it, only the glitches that noise made louder are found
SNR_EDGES = (5, 8, 12, 20, 40, 80, 200)  # match_triggers.py's bins


def class_line(name: str, glitches: pd.DataFrame) -> str:
    """Return the table's line for the glitches of one class."""
    loud = glitches[glitches["optimal_snr"] >= SNR_FROM]
    ratio = loud["ratio"].dropna()
    if ratio.empty:
        return f"{name:18s} {len(loud):4d}  none found"
    low, median, high = np.percentile(ratio, [16, 50, 84])
    error = np.sqrt(np.pi / 2) * (high - low) / 2 / np.sqrt(len(ratio))
    bins = pd.cut(glitches["optimal_snr"], SNR_EDGES)
    bin_medians = glitches.groupby(bins, observed=False)["ratio"].median()
    bin_text = " ".join(f"{value:6.2f}" for value in bin_medians)
    found = len(ratio) / len(loud)
    return f"{name:18s} {len(loud):4d}  {found:5.2f}  {median:6.3f} {error:.3f}  {low:5.2f}-{high:4.2f}  {bin_text}"


def print_table(path: Path) -> None:
    """Print the table of one matched.csv."""
    matched = pd.read_csv(path)
    matched["ratio"] = matched["omicron_snr"] / matched["optimal_snr"]
    print(f"\n== {path.parent.parent.name}, {path.parent.name}: {len(matched)} glitches; rho_hat / T, T >= {SNR_FROM}")
    bin_names = " ".join(f"{f'{low}-{high}':>6s}" for low, high in zip(SNR_EDGES[:-1], SNR_EDGES[1:]))
    print(f"{'class':18s} {'n':>4s}  found  median   +-     16-84 %   {bin_names}")
    for name, glitches in matched.groupby("cls"):
        print(class_line(name, glitches))


def main() -> None:
    """Print a table for every set and pipeline of a run."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="the run's results folder, with one folder per set")
    args = parser.parse_args()
    paths = sorted(args.run.glob("*/results_*/matched.csv"))
    if not paths:
        parser.error(f"no */results_*/matched.csv in {args.run}")
    for path in paths:
        print_table(path)


if __name__ == "__main__":
    main()
