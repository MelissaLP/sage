"""Preliminary run-4 results while the DAG runs: MATCH on each set's chunks whose Omicron output exists.

Only those chunks' injections are used: the others would count as not found. Omicron only (no sgnax).

    python prelim_match.py
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd

from common import CALIBRATION, CONFIG, PRELIM, RUN, segment_files


def finished_chunks(set_dir: Path) -> list:
    """Return (folder, index) of the chunks with both Omicron trigger files."""
    chunks = []
    for chunk_dir in sorted(set_dir.glob("chunk_*")):
        index = chunk_dir.name.split("_")[1]
        injected = chunk_dir / f"omicron_triggers_{index}.h5"
        control = chunk_dir / f"omicron_control_{index}.h5"
        if injected.exists() and control.exists():
            chunks.append((chunk_dir, index))
    return chunks


def match_set(set_dir: Path) -> None:
    """Join the finished chunks' injections and run match_triggers.py on them, with --segments."""
    chunks = finished_chunks(set_dir)
    if not chunks:
        print(set_dir.name, "no finished chunks", flush=True)
        return
    out = PRELIM / set_dir.name
    out.mkdir(parents=True, exist_ok=True)
    tables = [pd.read_csv(chunk_dir / f"injections_{index}.csv") for chunk_dir, index in chunks]
    pd.concat(tables, ignore_index=True).sort_values("gps").to_csv(out / "injections.csv", index=False)
    triggers = [str(chunk_dir / f"omicron_triggers_{index}.h5") for chunk_dir, index in chunks]
    control = [str(chunk_dir / f"omicron_control_{index}.h5") for chunk_dir, index in chunks]
    segments = segment_files(set_dir.name)
    print(f"== {set_dir.name}: {len(chunks)} chunks with Omicron output, {len(segments)} segment files", flush=True)
    command = [sys.executable, str(CALIBRATION / "match_triggers.py"), str(out / "injections.csv"), *triggers,
               "--config", str(CONFIG), "--reference", "omicron_snr_target", "--control", *control,
               "--segments", *segments, "--out-dir", str(out / "results_omicron")]
    subprocess.run(command, check=True)


def main() -> None:
    """Match every set in RUN."""
    for set_dir in sorted(RUN.glob("O*_*")):
        match_set(set_dir)


if __name__ == "__main__":
    main()
