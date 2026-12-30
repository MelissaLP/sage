"""
Choose the clean gaps of one detector's real noise, in one observing run, where the real-noise calibration injects
its glitches (README.md, Section 9.2), and split them into chunks, one list per chunk for make_injections.py --gaps.

The gaps are those of gwpy-experiments' dq_data, version v3: stretches between consecutive production Omicron
triggers whose whitened Q-transform passes the Gaussianity test (p-value above P_VALUE). One glitch goes at the centre
of each gap, GLITCH_OFFSET seconds into a stretch of STRETCH seconds. Omicron and sgnax both cut the stretch into 64 s
segments overlapping by 4 s from its start (0-64, 60-124, 120-184 s), and the glitch is the centre of the third: Omicron
analyses its first 184 s as one chunk (launch_real.sh sets chunk-duration 184); sgnax analyses all of it, and needs the
120 s before the glitch's segment for its running PSD to settle and the 40 s after it because its whitened output
stops before the end of the data (~36 s in a 124 s frame, ~18 s in a 224 s one; run 5's 124 s frames lost every
glitch's segment, 26 Dec 2026).

- A class's glitch must fit in its gap: duration (the config's) + 2 * MARGIN <= gap length. Classes are served from
  the longest glitch down, so the long scattered-light trains get the long gaps; within a class the gaps are drawn at
  random (seeded).
- Each stretch must lie in frames on disk, of one frame type; the frames are found with one datafind query per frame
  type, on the submit host. The strain is v3's (dq_data), on the production triggers' channel (SOURCES): H1 and L1
  in O3 the online GDS-CALIB_STRAIN (<ifo>_HOFT_C00), in O4 GDS-CALIB_STRAIN_CLEAN_AR (<ifo>_HOFT_C00_AR only: the _AR
  frames add _AR to every channel name, and one frame type keeps one channel per set for the control's Omicron); V1
  Hrec_hoft_16384Hz (V1Online, else HoftOnline), float32 on disk, which make_injections.py converts to float64.
- Within a chunk no two stretches overlap (Omicron analyses a chunk's frames together); across chunks they may.

Run on ldas-osg, in the igwn environment (gwdatafind, with the site's GWDATAFIND_SERVER), once per set (a run and
a detector), each into its own folder <calibration>/<name>/<run>_<ifo>, which launch_real.sh then finds:

    python eucaif/omicron_calibration/select_gaps.py \\
        ~/GANs/gwpy-experiments/dq_data/pre_clean_segments_O3a_H1_v3.csv \\
        ~/GANs/gwpy-experiments/dq_data/pre_clean_segments_O3b_H1_v3.csv \\
        --config eucaif/omicron_calibration/sage_v2_calibration_corrected.yaml --per-class 1000 --chunks 120 \\
        --run O3 --ifo H1 --segments /scratch/melissa.lopez/dq_work/O3?_H1/dq_segments_*.csv \\
        --out-dir /scratch/melissa.lopez/calibration/run4_real/O3_H1

For O4: the O4a and O4b tables (dq_data has no O4c; V1 has no O4a), --run O4.

Output: <out-dir>/gaps/source.txt (detector, channel, first frame type: for launch_real.sh) and
<out-dir>/gaps/gaps_chunk_<i>.csv, one row per glitch: cls, gap_start, gap_end, centre, start (the stretch's
first GPS second), channel (the strain channel to read), frames (the frame files covering the stretch, separated by
";").
"""

import argparse
import bisect
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import yaml
from gwdatafind import find_urls

P_VALUE = 0.05  # a gap is clean above this (dq_data's threshold)
STRETCH = 224  # s of real strain per frame (the docstring)
GLITCH_OFFSET = 152  # s from the stretch's start to the gap's centre: the middle of the third 64 s segment
MARGIN = 0.5  # s kept free between the glitch's ends and the gap's ends
# v3's strain per (detector, run), as dq_data's clean_data_utils: the channel and its frame types, preferred first
SOURCES = {
    ("H1", "O3"): ("H1:GDS-CALIB_STRAIN", ["H1_HOFT_C00"]),
    ("H1", "O4"): ("H1:GDS-CALIB_STRAIN_CLEAN_AR", ["H1_HOFT_C00_AR"]),
    ("L1", "O3"): ("L1:GDS-CALIB_STRAIN", ["L1_HOFT_C00"]),
    ("L1", "O4"): ("L1:GDS-CALIB_STRAIN_CLEAN_AR", ["L1_HOFT_C00_AR"]),
    ("V1", "O3"): ("V1:Hrec_hoft_16384Hz", ["V1Online", "HoftOnline"]),
    ("V1", "O4"): ("V1:Hrec_hoft_16384Hz", ["V1Online", "HoftOnline"]),
}


def clean_gaps(tables: list) -> pd.DataFrame:
    """Return the clean gaps of the given dq_data tables, with their centre and the start of their stretch."""
    gaps = []
    for table in tables:
        rows = pd.read_csv(table, index_col=0)
        p_values = pd.to_numeric(rows["p_values"], errors="coerce")
        gaps.append(rows[p_values > P_VALUE][["start_time", "end_time"]])
    gaps = pd.concat(gaps, ignore_index=True).rename(columns={"start_time": "gap_start", "end_time": "gap_end"})
    gaps["centre"] = (gaps["gap_start"] + gaps["gap_end"]) / 2
    # an integer start keeps the frame names whole seconds (make_injections.py names frames by GPS second)
    gaps["start"] = np.floor(gaps["centre"]).astype(int) - GLITCH_OFFSET
    return gaps.sort_values("centre").reset_index(drop=True)


def inside_segments(gaps: pd.DataFrame, segment_files: list) -> np.ndarray:
    """Return, for each gap, whether its whole stretch lies inside one of dq_data's science segments.

    The gap is inside one, but a stretch around a gap near a segment's edge can reach past it: C00 and V1 frames
    exist out of observing too, and run 4 hit a lock loss there (25 Dec 2026).
    """
    segments = pd.concat([pd.read_csv(path) for path in segment_files]).sort_values("start_time").to_numpy()
    starts = gaps["start"].to_numpy()
    # the last segment starting at or before each stretch is the only one that can hold it
    index = np.searchsorted(segments[:, 0], starts, side="right") - 1
    candidate = segments[index.clip(0)]
    return (index >= 0) & (starts >= candidate[:, 0]) & (starts + STRETCH <= candidate[:, 1])


def frame_files(gaps: pd.DataFrame, observatory: str, frametypes: list) -> list:
    """Return, for each gap, the frame files covering its stretch joined by ";", from the first frame type that covers
    all of it, or "" if none does."""
    covering = [""] * len(gaps)
    for frametype in frametypes:
        found = frame_files_of_type(gaps, observatory, frametype)
        for row, paths in enumerate(found):
            if covering[row] == "":
                covering[row] = paths
    return covering


def frame_files_of_type(gaps: pd.DataFrame, observatory: str, frametype: str) -> list:
    """Return, for each gap, the files of one frame type covering its stretch joined by ";", or "" if some of it is
    missing."""
    first, last = int(gaps["start"].min()), int(gaps["start"].max()) + STRETCH
    # the query spans the whole run, so it has gaps between science segments; coverage is checked per stretch below
    urls = find_urls(observatory, frametype, first, last, urltype="file", on_gaps="ignore")
    spans = []
    for url in urls:
        path = urlparse(url).path
        _, _, gps, duration = Path(path).stem.split("-")
        spans.append((int(gps), int(gps) + int(duration), path))
    spans.sort()
    span_starts = [span[0] for span in spans]
    covering = []
    for start in gaps["start"]:
        end = start + STRETCH
        # the files that can overlap [start, end): from the last one starting at or before start
        first_file = max(bisect.bisect_right(span_starts, start) - 1, 0)
        paths, covered = [], 0
        for span_start, span_end, path in spans[first_file:]:
            if span_start >= end:
                break
            if span_end > start:
                paths.append(path)
                covered += min(span_end, end) - max(span_start, start)
        covering.append(";".join(paths) if covered >= STRETCH else "")
    return covering


def assign_classes(gaps: pd.DataFrame, durations: dict, per_class: int, seed: int) -> pd.DataFrame:
    """Return per_class gaps for each class, the longest glitches first, each gap used once."""
    rng = np.random.default_rng(seed)
    lengths = (gaps["gap_end"] - gaps["gap_start"]).to_numpy()
    free = np.ones(len(gaps), dtype=bool)
    chosen = []
    for name in sorted(durations, key=durations.get, reverse=True):
        fits = np.flatnonzero(free & (lengths >= durations[name] + 2 * MARGIN))
        if len(fits) < per_class:
            raise ValueError(f"{name}: {len(fits)} free gaps fit its {durations[name]} s glitch, {per_class} needed")
        picked = rng.choice(fits, size=per_class, replace=False)
        free[picked] = False
        chosen.append(gaps.iloc[picked].assign(cls=name))
        print(f"{name:20s} {durations[name]:5.1f} s: {len(fits)} gaps fit, {per_class} taken")
    return pd.concat(chosen).sort_values("centre").reset_index(drop=True)


def split_chunks(chosen: pd.DataFrame, chunks: int) -> list:
    """Split the gaps (in time order) into chunks whose stretches do not overlap: each gap goes to the next chunk,
    in turn, whose last stretch ends before it starts."""
    members = [[] for _ in range(chunks)]
    last_end = [-np.inf] * chunks
    for row, start in enumerate(chosen["start"]):
        for offset in range(chunks):
            chunk = (row + offset) % chunks
            if last_end[chunk] <= start:
                members[chunk].append(row)
                last_end[chunk] = start + STRETCH
                break
        else:
            raise ValueError(f"gap at {start}: its stretch overlaps a stretch in every chunk")
    return [chosen.iloc[rows] for rows in members]


def main() -> None:
    """Choose the gaps and write one list per chunk."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tables", nargs="+", help="dq_data's pre_clean_segments_<run>_L1_v3.csv tables")
    parser.add_argument("--config", required=True, help="the population (its classes and their durations)")
    parser.add_argument("--per-class", type=int, default=1000)
    parser.add_argument("--chunks", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run", choices=["O3", "O4"], required=True, help="the observing run of the tables")
    parser.add_argument("--ifo", choices=["H1", "L1", "V1"], required=True, help="the detector of the tables")
    parser.add_argument("--segments", nargs="+", required=True,
                        help="dq_data's science segments of the tables' run parts (get_dq_segments.py: "
                        "<work_dir>/<run>_<ifo>/dq_segments_<run>_<ifo>.csv): a stretch must lie inside one")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    classes = yaml.safe_load(Path(args.config).read_text())
    durations = {name: float(c["duration"]) for name, c in classes["classes"].items()}
    gaps = clean_gaps(args.tables)
    in_science = inside_segments(gaps, args.segments)
    print(f"{len(gaps)} clean gaps, {in_science.sum()} with their {STRETCH} s stretch inside a science segment")
    gaps = gaps[in_science].reset_index(drop=True)
    channel, frametypes = SOURCES[(args.ifo, args.run)]
    gaps["channel"] = channel
    gaps["frames"] = frame_files(gaps, args.ifo[0], frametypes)
    on_disk = gaps[gaps["frames"] != ""].reset_index(drop=True)
    print(f"{len(gaps)} clean gaps, {len(on_disk)} with their {STRETCH} s stretch in {' or '.join(frametypes)} frames")
    chosen = assign_classes(on_disk, durations, args.per_class, args.seed)

    out = args.out_dir / "gaps"
    out.mkdir(parents=True, exist_ok=True)
    # what launch_real.sh needs for this set's Omicron settings (the control's channel and frame type)
    (out / "source.txt").write_text(f"{args.ifo} {channel} {frametypes[0]}\n")
    columns = ["cls", "gap_start", "gap_end", "centre", "start", "channel", "frames"]
    for chunk, rows in enumerate(split_chunks(chosen, args.chunks)):
        rows[columns].to_csv(out / f"gaps_chunk_{chunk}.csv", index=False)
        print(f"chunk {chunk}: {len(rows)} glitches")


if __name__ == "__main__":
    main()
