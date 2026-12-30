"""Slide figure: Omicron's SNR against the SNR SAGE injected, one colour per glitch class.

Each injection is matched to the loudest Omicron trigger within +-0.1 s of its time; unmatched injections are left
out. The legend gives each class's median ratio Omicron / SAGE over its matched injections. Run from SAGE's root, in
the igwn environment:

    python eucaif/omicron_calibration/slide_calibration.py ~/GANs/omicron_calibration --out calibration.png
"""

import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # after choosing the backend
from match_triggers import loudest_near, read_triggers

WINDOW = 0.1  # s, half-width of the matching window
# Okabe-Ito without black and yellow (too light on white), plus two darker hues; checked for colour-blind
# separation. The weakest pair (pink, green) is told apart by its marker too.
COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#882255", "#999933"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def match(run: str, pattern: str) -> pd.DataFrame:
    """Return the injections with the SNR of the loudest trigger within WINDOW (NaN where there is none)."""
    injections = pd.read_csv(os.path.join(run, "injections", "injections.csv"))
    triggers = read_triggers([os.path.join(run, pattern)])
    windows = np.full(len(injections), WINDOW)
    nearest = loudest_near(injections["gps"].to_numpy(), triggers, windows)
    return pd.concat([injections[["cls", "optimal_snr"]], nearest["omicron_snr"]], axis=1)


def from_matched(path: str) -> pd.DataFrame:
    """Return match_triggers.py's matched.csv, keeping only triggers within WINDOW of the injection.

    match_triggers.py took the loudest trigger in a wider window (at least half the class's duration). Where that
    trigger is within WINDOW it is also the loudest within WINDOW; where it is not, a fainter one within WINDOW is
    missed, so this counts slightly fewer matches than reading the triggers would.
    """
    matched = pd.read_csv(path)
    far = (matched["trigger_time"] - matched["gps"]).abs() > WINDOW
    matched.loc[far, "omicron_snr"] = np.nan
    return matched[["cls", "optimal_snr", "omicron_snr"]]


def plot(matched: pd.DataFrame, out: str) -> None:
    """Scatter per class on log axes, with y = x and each class's median ratio in the legend."""
    found = matched.dropna(subset=["omicron_snr"])
    medians = (found["omicron_snr"] / found["optimal_snr"]).groupby(found["cls"]).median()
    classes = medians.sort_values(ascending=False).index  # legend from the best-measured class down
    fig, axis = plt.subplots(figsize=(8, 5), facecolor="white")
    for number, name in enumerate(classes):
        rows = found[found["cls"] == name]
        axis.scatter(rows["optimal_snr"], rows["omicron_snr"], s=18, alpha=0.6, color=COLOURS[number],
                     marker=MARKERS[number], linewidths=0, label=f"{name}  ({medians[name]:.2f})")
    low = 0.9 * min(found["optimal_snr"].min(), found["omicron_snr"].min())
    high = 1.1 * max(found["optimal_snr"].max(), found["omicron_snr"].max())
    axis.plot([low, high], [low, high], color="#52514e", lw=1.2, ls="--", label="y = x")
    axis.set(xscale="log", yscale="log", xlim=(low, high), ylim=(low, high))
    axis.set_xlabel("SNR injected by SAGE", fontsize=14)
    axis.set_ylabel("Omicron SNR", fontsize=14)
    axis.tick_params(labelsize=14)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    legend = axis.legend(title="class  (median Omicron / SAGE)", fontsize=12, title_fontsize=12, frameon=False,
                         loc="upper left", markerscale=1.5)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"wrote {out}: {len(found)} of {len(matched)} injections matched within +-{WINDOW} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="?", help="the calibration run: injections/injections.csv and the Omicron triggers")
    parser.add_argument("--triggers", default="omicron/triggers/*/*.h5", help="trigger files, relative to run")
    parser.add_argument("--matched", help="match_triggers.py's matched.csv, when the trigger files are gone")
    parser.add_argument("--out", default="calibration.png")
    args = parser.parse_args()
    if args.matched:
        plot(from_matched(os.path.expanduser(args.matched)), args.out)
    else:
        plot(match(os.path.expanduser(args.run), args.triggers), args.out)


if __name__ == "__main__":
    main()
