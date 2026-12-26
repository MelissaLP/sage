"""Where sgnax drops chunks for having too many above-threshold tiles, relative to the SAGE frames' starts.

sgnax logs "dropping chunk at GPS <t>: more than <N> above-threshold tiles" (its max_chunk_tiles cap). If the dropped
chunks start at a frame's first second, the cause is the frame's edge (a standalone 124 s file, nothing before it to
pad the whitening with), not the glitch, which sits in the middle of the stretch. Prints how many dropped chunks
there are, how many start exactly at a frame's start, and the distribution of their offset from the nearest start.

    python sgnax_drops.py
"""

import re

import pandas as pd

from common import RUN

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


if __name__ == "__main__":
    main()
