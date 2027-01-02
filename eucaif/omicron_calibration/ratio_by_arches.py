r"""Omicron's (or sgnax's) ratio SNR / optimal SNR of fast scattering, for each number of arches.

Omicron reports its loudest tile, which holds about one arch, so the ratio should fall with the number of arches M, as
kappa_1 / sqrt(M) for equal arches (README.md, Section 4.1). For each class and each ``n_arches`` this prints the ratio
k_bar as fit_ratio.py measures it (the mean of the medians in the SNR bins above 12), and the ``omicron_ratio`` table that
GlitchPopulation reads. ``n_arches`` counts half cycles of the fast motion: in a 2 Hz train every second arch is low.

Usage, from the SAGE repo root, for each pipeline's results folder:
    PYTHONPATH=.:eucaif/omicron_calibration python eucaif/omicron_calibration/ratio_by_arches.py \
        results_omicron/matched.csv
"""

import argparse
import math

import pandas as pd
from fit_ratio import K_MAX, measure_class_ratio


def main() -> None:
    """Print the ratio of each class, and of each number of arches where the class has one."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("matched", help="matched.csv of match_triggers.py")
    args = parser.parse_args()
    matched = pd.read_csv(args.matched)
    # a ratio above K_MAX is a neighbouring injection's trigger, as in fit_ratio.py; a glitch not found stays
    neighbour = matched["omicron_snr"] / matched["optimal_snr"] > K_MAX
    matched = matched[~neighbour]
    for name, rows in matched.groupby("cls"):
        print(f"\n{name}: {len(rows)} glitches, ratio {measure_class_ratio(rows):.3f}")
        if rows["n_arches"].isna().all():
            continue
        points = []
        for count, of_count in rows.groupby("n_arches"):
            ratio = measure_class_ratio(of_count)
            points.append([int(count), round(ratio, 4)])
            print(f"  {int(count):2d} arches: {len(of_count)} glitches, ratio {ratio:.3f}, "
                  f"ratio x sqrt(arches) {ratio * math.sqrt(count):.3f}")
        print(f"  omicron_ratio: {{parameter: n_arches, points: {points}}}")


if __name__ == "__main__":
    main()
