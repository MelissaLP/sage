"""sgnax's tails in the real-noise violins (plot_real.py): the glitches whose SNR sgnax and Omicron measure differently.

Both programs analyse the same frames, so each glitch has two SNRs of the same strain, and their ratio sgnax / Omicron
does not depend on the glitch's target SNR or on how much of it one tile holds. A glitch is an outlier above HIGH or
below LOW (choices, well outside the few per cent by which the two normally differ). Printed per set, for the glitches
with a target SNR of at least SNR_FROM that both programs found:

- per class, the share of outliers on each side;
- the high outliers, the low ones and the others compared. "far" is the share whose sgnax trigger lies more than FAR s
  from Omicron's: if it is high, the two triggers are different tiles or different glitches, and if it is low, sgnax
  measures the same tile with another SNR, which points to its whitening. "omicron/T" and "sgnax/T" tell which of the
  two programs left the target. "days" is the number of different days, few if the outliers come in bad periods;
- by Omicron's peak frequency, the ratio's median and 2.5th and 97.5th percentiles: a tail only at low frequencies
  points to noise that changes there;
- the most extreme glitches.

    python sgnax_tail.py ~/GANs/omicron_calibration/run6_real
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SNR_FROM = 12  # as fit_ratio.py: below it, only the glitches that noise made louder are found
HIGH = 1.3
LOW = 0.7
FAR = 0.25  # s
FREQUENCY_EDGES = [0, 16, 24, 32, 64, 128, 512, np.inf]  # Hz
DAY = 86400  # s
NUM_EXTREME = 6


def paired_glitches(set_dir: Path) -> pd.DataFrame:
    """Return the set's loud glitches found by both programs, with both triggers and the ratio of their SNRs."""
    trigger_columns = ["omicron_snr", "trigger_time", "trigger_frequency"]
    omicron = pd.read_csv(set_dir / "results_omicron/matched.csv")
    sgnax = pd.read_csv(set_dir / "results_sgnax/matched.csv")
    pairs = omicron[["gps", "cls", "optimal_snr", *trigger_columns]].merge(
        # match_triggers.py names the SNR column omicron_snr for both programs
        sgnax[["gps", "cls", *trigger_columns]], on=["gps", "cls"], suffixes=("_omicron", "_sgnax"), validate="1:1"
    )
    pairs = pairs.rename(columns={"omicron_snr_omicron": "snr_omicron", "omicron_snr_sgnax": "snr_sgnax"})
    pairs = pairs[pairs["optimal_snr"] >= SNR_FROM].dropna().reset_index(drop=True)
    pairs["ratio"] = pairs["snr_sgnax"] / pairs["snr_omicron"]
    pairs["group"] = "others"
    pairs.loc[pairs["ratio"] > HIGH, "group"] = "high"
    pairs.loc[pairs["ratio"] < LOW, "group"] = "low"
    pairs["omicron/T"] = pairs["snr_omicron"] / pairs["optimal_snr"]
    pairs["sgnax/T"] = pairs["snr_sgnax"] / pairs["optimal_snr"]
    pairs["far"] = (pairs["trigger_time_sgnax"] - pairs["trigger_time_omicron"]).abs() > FAR
    pairs["day"] = pairs["gps"] // DAY
    return pairs


def print_set(name: str, pairs: pd.DataFrame) -> None:
    """Print the tables of one set."""
    print(f"\n== {name}: {len(pairs)} glitches found by both; high: sgnax/Omicron > {HIGH}, low: < {LOW}")
    shares = pd.DataFrame({"n": pairs.groupby("cls").size()})
    shares["high %"] = 100 * (pairs["group"] == "high").groupby(pairs["cls"]).mean()
    shares["low %"] = 100 * (pairs["group"] == "low").groupby(pairs["cls"]).mean()
    print(shares.round(1).to_string())

    groups = pairs.groupby("group").agg(
        n=("ratio", "size"), T=("optimal_snr", "median"), omicron_T=("omicron/T", "median"),
        sgnax_T=("sgnax/T", "median"), f_omicron=("trigger_frequency_omicron", "median"),
        f_sgnax=("trigger_frequency_sgnax", "median"), far=("far", "mean"), days=("day", "nunique"),
    )
    print("\n" + groups.round(2).to_string())

    bins = pd.cut(pairs["trigger_frequency_omicron"], FREQUENCY_EDGES)
    by_frequency = pairs.groupby(bins, observed=True)["ratio"].describe(percentiles=[0.025, 0.5, 0.975])
    print("\n" + by_frequency[["count", "2.5%", "50%", "97.5%"]].round(2).to_string())

    ordered = pairs.sort_values("ratio")
    extreme = pd.concat([ordered.head(NUM_EXTREME), ordered.tail(NUM_EXTREME)])
    columns = ["gps", "cls", "optimal_snr", "snr_omicron", "snr_sgnax", "ratio", "trigger_frequency_omicron",
               "trigger_frequency_sgnax", "far"]
    # the GPS time in full: pandas would round it to seven digits
    print("\n" + extreme[columns].round(2).to_string(index=False, formatters={"gps": "{:.2f}".format}))


def main() -> None:
    """Print the comparison for every set with both programs' results."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="the run's results folder, with one folder per set")
    args = parser.parse_args()
    paths = sorted(args.run.glob("*/results_sgnax/matched.csv"))
    if not paths:
        parser.error(f"no */results_sgnax/matched.csv in {args.run}")
    for path in paths:
        print_set(path.parent.parent.name, paired_glitches(path.parent.parent))


if __name__ == "__main__":
    main()
