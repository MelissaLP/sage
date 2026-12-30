"""Does real noise spread the Omicron SNRs more than Gaussian noise does?

For each class, the 1 sigma band is the 16th to 84th percentile of rho_hat / T in Gaussian noise (run 3), with T the
target Omicron SNR of a glitch and rho_hat the SNR of its trigger. By construction it holds 68 % of run 3's glitches.
The first table gives the share of the real-noise glitches inside the same band: 68 % if real noise adds neither a
shift nor a spread, less if it does. The second gives the share within TOLERANCE of the target, which tells how close
to its target a single glitch comes, in Gaussian noise too.

Both use the found glitches with T >= SNR_FROM. The error of a share is about 2.5 % for 750 glitches: 1.7 % from
counting them, and as much from the band's own edges, if run 3 has as many.

    python real_spread.py ~/GANs/omicron_calibration/run6_real ~/GANs/omicron_calibration/gaussian_run3
"""

import argparse
from pathlib import Path

import pandas as pd

SNR_FROM = 12  # as fit_ratio.py: below it, only the glitches that noise made louder are found
TOLERANCE = 0.2  # a choice


def read_ratios(folder: Path) -> pd.DataFrame:
    """Return the class and rho_hat / T of the loud glitches that Omicron found in folder's set."""
    matched = pd.read_csv(folder / "results_omicron/matched.csv")
    loud = matched[(matched["optimal_snr"] >= SNR_FROM) & matched["omicron_snr"].notna()]
    return pd.DataFrame({"cls": loud["cls"], "ratio": loud["omicron_snr"] / loud["optimal_snr"]})


def percent_inside(ratios: pd.DataFrame, low: pd.Series, high: pd.Series) -> pd.Series:
    """Return the per cent of each class's ratios between the class's low and high."""
    inside = (ratios["ratio"] >= ratios["cls"].map(low)) & (ratios["ratio"] <= ratios["cls"].map(high))
    return 100 * inside.groupby(ratios["cls"]).mean()


def main() -> None:
    """Print the two tables, one row per class and one column per set."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="the real-noise run's results folder, with one folder per set")
    parser.add_argument("gaussian", type=Path, help="run 3's folder, with results_omicron/matched.csv")
    args = parser.parse_args()
    paths = sorted(args.run.glob("*/results_omicron/matched.csv"))
    if not paths:
        parser.error(f"no */results_omicron/matched.csv in {args.run}")

    gaussian = read_ratios(args.gaussian)
    classes = gaussian.groupby("cls")["ratio"]
    band_low, band_high = classes.quantile(0.16), classes.quantile(0.84)
    near_low = pd.Series(1 - TOLERANCE, index=band_low.index)
    near_high = pd.Series(1 + TOLERANCE, index=band_low.index)

    in_band = pd.DataFrame({"from": band_low.round(2), "to": band_high.round(2)})
    near_target = pd.DataFrame({"Gaussian": percent_inside(gaussian, near_low, near_high)})
    for path in paths:
        set_dir = path.parent.parent
        ratios = read_ratios(set_dir)
        in_band[set_dir.name] = percent_inside(ratios, band_low, band_high).round(0)
        near_target[set_dir.name] = percent_inside(ratios, near_low, near_high)
    print("== % of the glitches in the Gaussian-noise 1 sigma band (68 % if real noise changes nothing)")
    print(in_band.to_string())
    print(f"\n== % of the glitches within {TOLERANCE:.0%} of the target")
    print(near_target.round(0).to_string())


if __name__ == "__main__":
    main()
