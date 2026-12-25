"""Ringdown in run 4: found fraction and SNR ratio against f0 and Q, and whether the matched trigger is at f0.

Needs prelim_match.py's matched.csv. Saves ringdown_check.png in the current folder.

    python ringdown_check.py O3_H1 O3_V1
"""

import argparse

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import PRELIM

matplotlib.use("Agg")
F0_EDGES = [70, 100, 130, 160, 190, 220, 250]  # Hz, the config's f0 range in six bins
Q_EDGES = [9, 12, 15, 18, 20]  # the config's Q range in four bins
NEAR_F0 = 0.3  # a choice: a trigger within 30 % of f0 counts as the ringdown itself


def ringdowns(set_name: str) -> pd.DataFrame:
    """Return the set's Ringdown rows of matched.csv, with found, ratio and the f0 and Q bins."""
    matched = pd.read_csv(PRELIM / set_name / "results_omicron/matched.csv")
    ring = matched[matched["cls"] == "Ringdown"].copy()
    ring["found"] = ring["omicron_snr"].notna()
    ring["ratio"] = ring["omicron_snr"] / ring["optimal_snr"]
    ring["f0_bin"] = pd.cut(ring["f0"], F0_EDGES)
    ring["q_bin"] = pd.cut(ring["q"], Q_EDGES)
    return ring


def print_tables(set_name: str, ring: pd.DataFrame) -> None:
    """Print found fraction and median ratio per f0 bin and per Q bin."""
    print(f"== {set_name}: {len(ring)} Ringdowns")
    for column in ["f0_bin", "q_bin"]:
        table = ring.groupby(column, observed=True).agg(n=("found", "size"), found=("found", "mean"),
                                                        ratio=("ratio", "median"))
        print(table.round(2).to_string())
    found = ring[ring["found"]]
    near = (np.abs(found["trigger_frequency"] / found["f0"] - 1) < NEAR_F0).mean()
    print(f"matched trigger within {100 * NEAR_F0:.0f} % of f0: {near:.2f} of the found ones")


def plot_set(axes_column: list, set_name: str, ring: pd.DataFrame) -> None:
    """Plot trigger frequency against f0, and Omicron SNR against target SNR."""
    found = ring[ring["found"]]
    top, bottom = axes_column
    top.scatter(found["f0"], found["trigger_frequency"], s=4, c=np.log10(found["optimal_snr"]))
    top.plot([70, 250], [70, 250], "k--", lw=1)
    top.set_yscale("log")
    top.set_xlabel("injected f0 [Hz]")
    top.set_ylabel("matched trigger frequency [Hz]")
    top.set_title(f"{set_name}: is the trigger at f0? (colour: log10 target SNR)")
    bottom.scatter(found["optimal_snr"], found["omicron_snr"], s=4, c=found["f0"])
    bottom.plot([5, 200], [5, 200], "k--", lw=1)
    bottom.set_xscale("log")
    bottom.set_yscale("log")
    bottom.set_xlabel("target SNR")
    bottom.set_ylabel("Omicron SNR")
    bottom.set_title(f"{set_name}: Omicron vs target SNR (colour: f0)")


def main() -> None:
    """Print the tables and save the figure for the chosen sets."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sets", nargs="+")
    args = parser.parse_args()
    figure, axes = plt.subplots(2, len(args.sets), figsize=(6.5 * len(args.sets), 10), squeeze=False)
    for column, set_name in enumerate(args.sets):
        ring = ringdowns(set_name)
        print_tables(set_name, ring)
        plot_set([axes[0, column], axes[1, column]], set_name, ring)
    figure.tight_layout()
    figure.savefig("ringdown_check.png", dpi=90)
    print("saved ringdown_check.png")


if __name__ == "__main__":
    main()
