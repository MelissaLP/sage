"""Where sgnax drops chunks for having too many above-threshold tiles, relative to the SAGE frames' starts.

sgnax logs "dropping chunk at GPS <t>: more than <N> above-threshold tiles" (its max_chunk_tiles cap). If the dropped
chunks start at a frame's first second, the cause is the frame's edge (a standalone 124 s file, nothing before it to
pad the whitening with), not the glitch, which sits in the middle of the stretch. Prints how many dropped chunks
there are, how many start exactly at a frame's start, and the distribution of their offset from the nearest start.

Then whether the glitch is lost with them. run_sgnax.sh cuts a frame into chunks of 64 s overlapping by 4 s, [0, 64]
and [60, 124] s, and the glitch sits 62-63 s into its frame, in the overlap: the second chunk may still find it. For
the chunks whose SGNAX output exists, sgnax's found fraction and median SNR ratio (to omicron_snr_target) are
compared between the glitches of frames with a dropped chunk and the others.

    python sgnax_drops.py
"""

import re  # noqa: I001 (match_triggers after common: see below)

import numpy as np
import pandas as pd

from common import MIN_WINDOW, RUN, class_durations
# after common, which puts match_triggers.py's folder on sys.path
from match_triggers import loudest_near, read_triggers

DROP_PATTERN = re.compile(r"dropping chunk at GPS ([0-9.]+)")
NEAR = 200  # s: an offset larger than this means the chunk is not near any frame start


def frame_starts() -> list:
    """Return the start GPS of every SAGE frame of the run (the gap lists' stretch starts), sorted."""
    starts = []
    for path in RUN.glob("O*_*/gaps/gaps_chunk_*.csv"):
        starts += [int(value) for value in pd.read_csv(path)["start"]]
    return sorted(starts)


def dropped_chunks() -> pd.DataFrame:
    """Return one row per dropped chunk in the SGNAX logs: the node's log file and the chunk's GPS."""
    rows = []
    for path in sorted(RUN.glob("logs/sgnax_SGNAX_*.err")):
        for line in path.read_text().splitlines():
            match = DROP_PATTERN.search(line)
            if match:
                rows.append({"log": path.name, "gps": float(match.group(1))})
    return pd.DataFrame(rows, columns=["log", "gps"])


def offset_from_nearest(gps: float, starts: pd.Series) -> float:
    """Return the chunk's GPS minus the nearest frame start (NaN if none is within NEAR seconds)."""
    offsets = gps - starts
    nearest = offsets.abs().idxmin()
    if abs(offsets[nearest]) > NEAR:
        return float("nan")
    return float(offsets[nearest])


def sgnax_matches(set_dir, durations: dict) -> pd.DataFrame:
    """Return the set's injections of chunks with SGNAX output, with the frame start and sgnax's loudest match."""
    parts = []
    for chunk_dir in sorted(set_dir.glob("chunk_*")):
        index = chunk_dir.name.split("_")[1]
        trigger_files = sorted(str(path) for path in chunk_dir.glob(f"sgnax_{index}/*.h5"))
        injections_path = chunk_dir / f"injections_{index}.csv"
        if not trigger_files or not injections_path.exists():
            continue
        injections = pd.read_csv(injections_path)
        gaps = pd.read_csv(set_dir / "gaps" / f"gaps_chunk_{index}.csv")
        injections["frame_start"] = gaps["start"].to_numpy()[injections["frame"].to_numpy()].astype(int)
        windows = np.array([max(MIN_WINDOW, durations[cls] / 2) for cls in injections["cls"]])
        found = loudest_near(injections["gps"].to_numpy(), read_triggers(trigger_files), windows)
        injections["sgnax_snr"] = found["omicron_snr"].to_numpy()
        parts.append(injections)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def compare_lost(dropped: pd.DataFrame) -> None:
    """Print, per set, sgnax's found fraction and median SNR ratio with and without a dropped chunk in the frame."""
    durations = class_durations()
    dropped_starts = set()
    for gps in dropped["gps"]:
        dropped_starts.add(int(gps))
    for set_dir in sorted(RUN.glob("O*_*")):
        matched = sgnax_matches(set_dir, durations)
        if matched.empty:
            print(f"{set_dir.name}: no chunk with SGNAX output")
            continue
        matched["dropped"] = matched["frame_start"].isin(dropped_starts)
        matched["found"] = matched["sgnax_snr"].notna()
        matched["ratio"] = matched["sgnax_snr"] / matched["omicron_snr_target"]
        table = matched.groupby("dropped").agg(n=("found", "size"), found=("found", "mean"), ratio=("ratio", "median"))
        print(f"== {set_dir.name} (dropped = a chunk of the glitch's frame was dropped)")
        print(table.round(3).to_string())


def main() -> None:
    """Print the counts and the offsets of the dropped chunks."""
    starts = pd.Series(frame_starts())
    dropped = dropped_chunks()
    logs = list(RUN.glob("logs/sgnax_SGNAX_*.err"))
    print(f"{RUN.name}: {dropped['log'].nunique()} of {len(logs)} SGNAX logs dropped chunks, {len(dropped)} in total")
    if dropped.empty:
        return
    dropped["offset"] = [offset_from_nearest(gps, starts) for gps in dropped["gps"]]
    at_start = (dropped["offset"] == 0).sum()
    print(f"{at_start} of {len(dropped)} dropped chunks start exactly at a frame's first second")
    print("seconds from the nearest frame start (NaN: none within 200 s), most common first:")
    print(dropped["offset"].value_counts(dropna=False).head(10).to_string())
    print("dropped chunks per log: " + dropped["log"].value_counts().describe()[["min", "50%", "max"]].to_string())
    compare_lost(dropped)


if __name__ == "__main__":
    main()
