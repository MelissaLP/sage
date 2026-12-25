"""Scattered light in run 4: the loudest control trigger (the real noise alone) in each injection's matching window.

For each class: how often a window holds any noise trigger, that trigger's SNR and frequency, and how often it is at
least as loud as what Omicron found with the glitch (only then can it replace the glitch in the match).
Needs prelim_match.py's matched.csv.

    python scattered_control.py O3_H1 O3_L1 O3_V1 O4_V1
"""

import argparse  # noqa: I001 (match_triggers after common: see below)

import numpy as np
import pandas as pd

from common import MIN_WINDOW, PRELIM, RUN, class_durations
# after common, which puts match_triggers.py's folder on sys.path (so ruff's import order cannot apply)
from match_triggers import loudest_near, read_triggers

COMPARISON_CLASSES = ["Blip", "Tomte"]  # short classes, for scale


def noise_in_windows(set_name: str, durations: dict) -> pd.DataFrame:
    """Return matched.csv with the loudest control trigger's SNR and frequency in each injection's window."""
    matched = pd.read_csv(PRELIM / set_name / "results_omicron/matched.csv")
    control = read_triggers([str(RUN / set_name / "chunk_*/omicron_control_*.h5")])
    windows = np.array([max(MIN_WINDOW, durations[cls] / 2) for cls in matched["cls"]])
    noise = loudest_near(matched["gps"].to_numpy(), control, windows)
    matched["noise_snr"] = noise["omicron_snr"].to_numpy()
    matched["noise_frequency"] = noise["trigger_frequency"].to_numpy()
    return matched


def main() -> None:
    """Print one table per set."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sets", nargs="+")
    args = parser.parse_args()
    durations = class_durations()
    for set_name in args.sets:
        matched = noise_in_windows(set_name, durations)
        scattered = sorted(cls for cls in matched["cls"].unique() if cls.startswith("ScatteredLight"))
        print(f"== {set_name}")
        print(f"{'class':20s} {'window':>6s} {'with noise':>10s} {'noise SNR p50/p90':>17s} {'noise f p50':>11s} "
              f"{'noise > glitch':>14s}")
        for cls in scattered + COMPARISON_CLASSES:
            rows = matched[matched["cls"] == cls]
            with_noise = rows["noise_snr"].notna()
            snr = rows["noise_snr"][with_noise]
            louder = (rows["noise_snr"] >= rows["omicron_snr"]).mean()
            print(f"{cls:20s} {durations[cls] / 2:6.2f} {with_noise.mean():10.2f} "
                  f"{snr.median():8.1f}/{snr.quantile(0.9):<8.1f} {rows['noise_frequency'].median():11.1f} "
                  f"{louder:14.2f}")


if __name__ == "__main__":
    main()
