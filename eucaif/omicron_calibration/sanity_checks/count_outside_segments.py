"""Count, per set and class, the run-4 stretches that are not entirely inside one science segment.

A stretch is STRETCH seconds from the gap list's ``start``; it is inside if one dq_data segment holds all of it.

    python count_outside_segments.py
"""

import numpy as np
import pandas as pd

from common import RUN, STRETCH, segment_files

FLAG_FRACTION = 0.10  # a choice: above this a class loses enough glitches to rerun the selection instead


def outside_segments(starts: np.ndarray, files: list) -> np.ndarray:
    """Return, for each stretch start, whether the stretch is not inside one segment."""
    segments = pd.concat([pd.read_csv(path) for path in files]).sort_values("start_time").to_numpy()
    # the last segment starting at or before each stretch is the only one that can hold it
    index = np.searchsorted(segments[:, 0], starts, side="right") - 1
    candidate = segments[index.clip(0)]
    inside = (index >= 0) & (starts >= candidate[:, 0]) & (starts + STRETCH <= candidate[:, 1])
    return ~inside


def main() -> None:
    """Print the counts for every set in RUN."""
    for set_dir in sorted(RUN.glob("O*_*")):
        files = segment_files(set_dir.name)
        if not files:
            print(set_dir.name, "no segment files")
            continue
        gaps = pd.concat([pd.read_csv(path) for path in set_dir.glob("gaps/gaps_chunk_*.csv")])
        gaps["outside"] = outside_segments(gaps["start"].to_numpy(), files)
        print(f"== {set_dir.name}: {gaps['outside'].sum()} of {len(gaps)} outside")
        fractions = gaps.groupby("cls")["outside"].mean().sort_values(ascending=False)
        for cls, fraction in fractions.items():
            flag = ""
            if fraction > FLAG_FRACTION:
                flag = f"  <-- over {100 * FLAG_FRACTION:.0f} %"
            print(f"   {cls:24s} {100 * fraction:5.1f} %{flag}")


if __name__ == "__main__":
    main()
