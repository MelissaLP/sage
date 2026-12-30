"""sgnax against Omicron on the same glitches of the same frames.

For every chunk with both outputs, each injected glitch is matched to the loudest trigger within its window (as in
match_triggers.py) in Omicron's and in sgnax's triggers. Frames where sgnax dropped a chunk are left out
(sgnax_drops.py). Printed per set:

- by bin of omicron_snr_target: the found fraction of each, and the median ratio of each SNR to the target, and of
  sgnax's to Omicron's for the glitches both found. If sgnax's ratio is the same in every bin, its SNR is a fixed
  fraction of Omicron's, and its lower found fraction is only that fraction pushing faint glitches under SNR 5.
- by bin of Omicron's peak frequency: the median sgnax/Omicron ratio. A ratio that changes with frequency points to
  sgnax's whitening (its PSD estimate) rather than to a normalisation constant.

    python sgnax_vs_omicron.py
"""

import numpy as np  # noqa: I001 (match_triggers after common: see below)
import pandas as pd

from common import MIN_WINDOW, RUN, class_durations
# after common, which puts match_triggers.py's folder on sys.path
from match_triggers import loudest_near, read_triggers
from sgnax_drops import dropped_chunks

SNR_EDGES = [5, 7.5, 10, 15, 30, 100, np.inf]
FREQUENCY_EDGES = [0, 64, 256, 1024, np.inf]  # Hz


def chunk_matches(set_dir, index: str, windows_by_class: dict) -> pd.DataFrame:
    """Return the chunk's injections with Omicron's and sgnax's loudest SNR (and Omicron's frequency) near each."""
    chunk_dir = set_dir / f"chunk_{index}"
    omicron_files = [str(chunk_dir / f"omicron_triggers_{index}.h5")]
    sgnax_files = sorted(str(path) for path in chunk_dir.glob(f"sgnax_{index}/*.h5"))
    injections = pd.read_csv(chunk_dir / f"injections_{index}.csv")
    gaps = pd.read_csv(set_dir / "gaps" / f"gaps_chunk_{index}.csv")
    injections["frame_start"] = gaps["start"].to_numpy()[injections["frame"].to_numpy()].astype(int)
    windows = np.array([windows_by_class[cls] for cls in injections["cls"]])
    times = injections["gps"].to_numpy()
    omicron = loudest_near(times, read_triggers(omicron_files), windows)
    sgnax = loudest_near(times, read_triggers(sgnax_files), windows)
    injections["omicron_snr"] = omicron["omicron_snr"].to_numpy()
    injections["omicron_frequency"] = omicron["trigger_frequency"].to_numpy()
    injections["sgnax_snr"] = sgnax["omicron_snr"].to_numpy()
    return injections


def set_matches(set_dir, windows_by_class: dict) -> pd.DataFrame:
    """Return the matches of every chunk of the set that has both Omicron and sgnax output."""
    parts = []
    for chunk_dir in sorted(set_dir.glob("chunk_*")):
        index = chunk_dir.name.split("_")[1]
        has_omicron = (chunk_dir / f"omicron_triggers_{index}.h5").exists()
        has_sgnax = any(chunk_dir.glob(f"sgnax_{index}/*.h5"))
        if has_omicron and has_sgnax:
            parts.append(chunk_matches(set_dir, index, windows_by_class))
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def summarise(group: pd.DataFrame) -> pd.Series:
    """Return the found fractions and median SNR ratios of a group of matched glitches."""
    both = group["omicron_snr"].notna() & group["sgnax_snr"].notna()
    return pd.Series({
        "n": len(group),
        "found_omicron": group["omicron_snr"].notna().mean(),
        "found_sgnax": group["sgnax_snr"].notna().mean(),
        "omicron/target": (group["omicron_snr"] / group["omicron_snr_target"]).median(),
        "sgnax/target": (group["sgnax_snr"] / group["omicron_snr_target"]).median(),
        "sgnax/omicron": (group["sgnax_snr"][both] / group["omicron_snr"][both]).median(),
    })


def main() -> None:
    """Print, per set, the comparison by target-SNR bin and by Omicron frequency bin."""
    windows_by_class = {}
    for cls, duration in class_durations().items():
        windows_by_class[cls] = max(MIN_WINDOW, duration / 2)
    dropped_starts = set()
    for gps in dropped_chunks()["gps"]:
        dropped_starts.add(int(gps))
    for set_dir in sorted(RUN.glob("O*_*")):
        matched = set_matches(set_dir, windows_by_class)
        if matched.empty:
            print(f"{set_dir.name}: no chunk with both outputs")
            continue
        kept = matched[~matched["frame_start"].isin(dropped_starts)].copy()
        print(f"== {set_dir.name}: {len(kept)} glitches ({len(matched) - len(kept)} left out: sgnax dropped a chunk)")
        kept["snr_bin"] = pd.cut(kept["omicron_snr_target"], SNR_EDGES, right=False)
        by_snr = kept.groupby("snr_bin", observed=True).apply(summarise)
        print(by_snr.round(3).to_string())
        kept["frequency_bin"] = pd.cut(kept["omicron_frequency"], FREQUENCY_EDGES, right=False)
        by_frequency = kept.groupby("frequency_bin", observed=True).apply(summarise)
        print(by_frequency[["n", "sgnax/omicron"]].round(3).to_string())


if __name__ == "__main__":
    main()
