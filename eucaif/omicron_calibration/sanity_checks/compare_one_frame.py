"""Omicron and sgnax on one frame of the single-frame test (single_frame_test.sh): the glitch and both tools' triggers.

Prints the injected glitch (class, place in the frame, target SNR), then for each tool its loudest trigger within the
class's matching window (as match_triggers.py) and the time span of all its triggers in the frame.

    python compare_one_frame.py <test folder>
"""

import argparse  # noqa: I001 (match_triggers after common: see below)
from pathlib import Path

import numpy as np
import pandas as pd

from common import MIN_WINDOW, class_durations
# after common, which puts match_triggers.py's folder on sys.path
from match_triggers import loudest_near, read_triggers


def describe(name: str, triggers: pd.DataFrame, glitch: pd.Series, window: float, frame_start: int) -> None:
    """Print one tool's loudest trigger near the glitch and the span of its triggers in the frame."""
    found = loudest_near(np.array([glitch["gps"]]), triggers, np.array([window])).iloc[0]
    offsets = triggers["time"].to_numpy() - frame_start
    print(f"{name}: {len(triggers)} triggers from {offsets.min():.1f} to {offsets.max():.1f} s")
    if np.isnan(found["omicron_snr"]):
        print(f"{name}: nothing within {window:.2f} s of the glitch")
        return
    print(f"{name}: SNR {found['omicron_snr']:.2f} ({found['omicron_snr'] / glitch['omicron_snr_target']:.2f} of the "
          f"target) at {found['trigger_frequency']:.1f} Hz, {found['trigger_time'] - glitch['gps']:+.3f} s from it")


def main() -> None:
    """Print the glitch and both tools' view of it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()

    glitch = pd.read_csv(args.folder / "chunk_test" / "injections.csv").iloc[0]
    frame = next((args.folder / "chunk_test" / "frames").glob("*.gwf"))
    frame_start = int(frame.stem.split("-")[2])
    window = max(MIN_WINDOW, class_durations()[glitch["cls"]] / 2)
    print(f"{glitch['cls']} at {glitch['gps'] - frame_start:.2f} s into {frame.name}, target SNR "
          f"{glitch['omicron_snr_target']:.2f} (optimal {glitch['optimal_snr']:.2f})")
    describe("omicron", read_triggers([str(args.folder / "omicron_out" / "*" / "*.h5")]), glitch, window, frame_start)
    describe("sgnax", read_triggers([str(args.folder / "sgnax" / "*.h5")]), glitch, window, frame_start)


if __name__ == "__main__":
    main()
