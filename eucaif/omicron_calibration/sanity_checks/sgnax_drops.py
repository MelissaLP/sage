"""Where sgnax drops chunks for having too many above-threshold tiles, relative to the SAGE frames' starts.

sgnax logs "dropping chunk at GPS <t>: more than <N> above-threshold tiles" (its max_chunk_tiles cap). If the dropped
chunks start at a frame's first second, the cause is the frame's edge (a standalone 124 s file, nothing before it to
pad the whitening with), not the glitch, which sits in the middle of the stretch. Prints how many dropped chunks
there are, how many start exactly at a frame's start, and the distribution of their offset from the nearest start.

Then whether the glitch is lost with them. run_sgnax.sh cuts a frame into chunks of 64 s overlapping by 4 s, [0, 64]
and [60, 124] s, and the glitch sits 62-63 s into its frame, in the overlap: the second chunk may still find it. For
the chunks whose SGNAX output exists, sgnax's found fraction and median SNR ratio (to omicron_snr_target) are
compared between the glitches of frames with a dropped chunk and the others.

Last, sgnax's trigger rate against the time since the frame's start, over all frames with SGNAX output. sgnax's
whitener (sgn-ligo's Whiten, LAL's PSD regressor) starts each frame with no PSD and builds it from the 16 s blocks it
has seen, one every 8 s: if the early, poorly estimated PSD whitens too loud, the rate is high for the first tens of
seconds and flat afterwards. The glitch itself adds a peak near 62 s.

    python sgnax_drops.py              # all three
    python sgnax_drops.py --rate-only  # only the trigger rate
"""

import argparse  # noqa: I001 (match_triggers after common: see below)
import re

import numpy as np
import pandas as pd

from common import MIN_WINDOW, RUN, STRETCH, class_durations
# after common, which puts match_triggers.py's folder on sys.path
from match_triggers import loudest_near, read_triggers

DROP_PATTERN = re.compile(r"dropping chunk at GPS ([0-9.]+)")
NEAR = 200  # s: an offset larger than this means the chunk is not near any frame start
RATE_BIN = 4  # s: width of the time-since-frame-start bins of the trigger rate
LOUD_SNR = 8  # a second rate column for triggers at or above this SNR, less dominated by threshold noise


def frame_starts() -> list:
    """Return the start GPS of every SAGE frame of the run (the gap lists' stretch starts), sorted."""
    starts = []
    for path in RUN.glob("O*_*/gaps/gaps_chunk_*.csv"):
        starts += [int(value) for value in pd.read_csv(path)["start"]]
    return sorted(starts)


def sgnax_logs() -> list:
    """Return the logs holding sgnax's messages: the SGNAX nodes' (runs 4 and 5) or the CHUNK jobs' (run 6 on)."""
    logs = list(RUN.glob("logs/sgnax_SGNAX_*.err")) + list(RUN.glob("logs/chunk_CHUNK_*.err"))
    return sorted(logs)


def dropped_chunks() -> pd.DataFrame:
    """Return one row per dropped chunk in the SGNAX logs: the node's log file and the chunk's GPS."""
    rows = []
    for path in sgnax_logs():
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


def offsets_in_set(set_dir) -> tuple:
    """Return the set's sgnax triggers' time since their frame's start, their SNR and the number of frames.

    Only chunks with SGNAX output count, so the number of frames is the denominator of the rate.
    """
    offsets = []
    snrs = []
    num_frames = 0
    for chunk_dir in sorted(set_dir.glob("chunk_*")):
        index = chunk_dir.name.split("_")[1]
        trigger_files = sorted(str(path) for path in chunk_dir.glob(f"sgnax_{index}/*.h5"))
        if not trigger_files:
            continue
        starts = np.sort(pd.read_csv(set_dir / "gaps" / f"gaps_chunk_{index}.csv")["start"].to_numpy())
        triggers = read_triggers(trigger_files)
        times = triggers["time"].to_numpy()
        # each trigger belongs to the latest frame that starts before it
        frame_index = np.searchsorted(starts, times, side="right") - 1
        offset = times - starts[np.clip(frame_index, 0, None)]
        inside = (frame_index >= 0) & (offset < STRETCH)
        offsets.append(offset[inside])
        snrs.append(triggers["snr"].to_numpy()[inside])
        num_frames += len(starts)
    if num_frames == 0:
        return np.array([]), np.array([]), 0
    return np.concatenate(offsets), np.concatenate(snrs), num_frames


def print_trigger_rate() -> None:
    """Print, per set, sgnax's trigger rate (per frame per second) in bins of time since the frame's start."""
    edges = np.arange(0, STRETCH + RATE_BIN, RATE_BIN)
    for set_dir in sorted(RUN.glob("O*_*")):
        offsets, snrs, num_frames = offsets_in_set(set_dir)
        if num_frames == 0:
            print(f"{set_dir.name}: no chunk with SGNAX output")
            continue
        all_counts, _ = np.histogram(offsets, bins=edges)
        loud_counts, _ = np.histogram(offsets[snrs >= LOUD_SNR], bins=edges)
        exposure = num_frames * RATE_BIN
        table = pd.DataFrame({
            "from_s": edges[:-1],
            "rate_all": all_counts / exposure,
            f"rate_snr{LOUD_SNR}": loud_counts / exposure,
        })
        print(f"== {set_dir.name}: sgnax triggers per frame per second, {num_frames} frames")
        print(table.round(4).to_string(index=False))


def main() -> None:
    """Print the counts and offsets of the dropped chunks, whether the glitch is lost, and the trigger rate."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rate-only", action="store_true", help="print only the trigger rate against time")
    args = parser.parse_args()
    if args.rate_only:
        print_trigger_rate()
        return
    starts = pd.Series(frame_starts())
    dropped = dropped_chunks()
    logs = sgnax_logs()
    print(f"{RUN.name}: {dropped['log'].nunique()} of {len(logs)} sgnax logs dropped chunks, {len(dropped)} in total")
    if dropped.empty:
        print_trigger_rate()
        return
    dropped["offset"] = [offset_from_nearest(gps, starts) for gps in dropped["gps"]]
    at_start = (dropped["offset"] == 0).sum()
    print(f"{at_start} of {len(dropped)} dropped chunks start exactly at a frame's first second")
    print("seconds from the nearest frame start (NaN: none within 200 s), most common first:")
    print(dropped["offset"].value_counts(dropna=False).head(10).to_string())
    print("dropped chunks per log: " + dropped["log"].value_counts().describe()[["min", "50%", "max"]].to_string())
    compare_lost(dropped)
    print_trigger_rate()


if __name__ == "__main__":
    main()
