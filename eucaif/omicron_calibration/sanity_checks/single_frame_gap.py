"""Write a one-row gap list for a single-frame test of the 224 s layout, from one gap of an earlier run.

The gap (its class, centre, channel) is taken from <set>/gaps/gaps_chunk_<chunk>.csv of CALIBRATION_RUN (run 5 by
default, 124 s frames); its stretch is placed as select_gaps.py now does (STRETCH s from floor(centre) -
GLITCH_OFFSET), checked against the science segments and given the frame files that cover it.

    python single_frame_gap.py O3_L1 31 96 --out gaps_test.csv
"""

import argparse  # noqa: I001 (select_gaps after common: see below)

import numpy as np
import pandas as pd

from common import RUN, segment_files
# after common, which puts select_gaps.py's folder on sys.path
from select_gaps import GLITCH_OFFSET, SOURCES, STRETCH, frame_files, inside_segments


def main() -> None:
    """Rebuild one gap's row with the new stretch and write it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("set", help="e.g. O3_L1")
    parser.add_argument("chunk", type=int)
    parser.add_argument("row", type=int, help="row of the chunk's gap list")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    gaps = pd.read_csv(RUN / args.set / "gaps" / f"gaps_chunk_{args.chunk}.csv")
    row = gaps.iloc[[args.row]].copy().reset_index(drop=True)
    row["start"] = np.floor(row["centre"]).astype(int) - GLITCH_OFFSET
    run, ifo = args.set.split("_")
    if not inside_segments(row, segment_files(args.set))[0]:
        raise SystemExit(f"the {STRETCH} s stretch from {row['start'][0]} leaves the science segments: try another row")
    _, frametypes = SOURCES[(ifo, run)]
    row["frames"] = frame_files(row, ifo[0], frametypes)
    if row["frames"][0] == "":
        raise SystemExit(f"no {' or '.join(frametypes)} frames cover the stretch: try another row")
    row.to_csv(args.out, index=False)
    print(f"{row['cls'][0]} at {row['centre'][0]:.2f}, stretch {row['start'][0]} + {STRETCH} s -> {args.out}")


if __name__ == "__main__":
    main()
