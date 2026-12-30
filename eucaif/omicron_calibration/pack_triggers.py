"""
Pack many trigger files (Omicron's per-segment HDF5 files, or sgnax's per-frame files) into one HDF5 file with a
single 'triggers' table, every column kept, which match_triggers.py reads as an Omicron file. With ``--delete``, the
given folders are then removed, only if the packed file holds as many triggers as the files it was made from.

run_chunk.sh runs it at the end of each chunk: Omicron writes one HDF5 file per 60 s segment (17 per frame) and sgnax
one per frame. With pyomicron's DAG (--skip-rm), Omicron also left ROOT and XML files, which are not read.

Usage:

    python pack_triggers.py "chunk_0/omicron/triggers/*/*.h5" --out chunk_0/omicron_triggers.h5 \\
        --delete chunk_0/omicron/triggers
"""

import argparse
import glob
import shutil
from pathlib import Path

import h5py
import numpy as np


def read_tables(path: str) -> list:
    """Return the structured trigger tables of one file: Omicron's 'triggers' table, or every dataset of sgnax's
    channel groups (the snax layout, one dataset per cadence epoch)."""
    with h5py.File(path, "r") as f:
        if "triggers" in f:
            return [f["triggers"][:]]
        return [group[name][:] for group in f.values() if isinstance(group, h5py.Group) for name in group]


def pack(patterns: list, out: Path) -> int:
    """Write every trigger of the files matching ``patterns`` to ``out``; return how many there are."""
    paths = sorted({path for pattern in patterns for path in glob.glob(pattern)})
    if not paths:
        raise FileNotFoundError(f"no trigger files in {patterns}")
    tables = []
    for path in paths:
        tables += read_tables(path)
    triggers = np.concatenate(tables)  # fails if the files' columns differ, rather than mixing them
    with h5py.File(out, "w") as f:
        f.create_dataset("triggers", data=triggers, compression="gzip")
        f.attrs["source_files"] = len(paths)
    print(f"{len(triggers)} triggers from {len(paths)} files -> {out}")
    return len(triggers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("patterns", nargs="+", help="trigger files (globs allowed)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--delete", nargs="*", default=[], help="folders to remove once the packed file is checked")
    args = parser.parse_args()
    expected = pack(args.patterns, args.out)
    with h5py.File(args.out, "r") as f:
        written = len(f["triggers"])
    if written != expected:
        raise RuntimeError(f"{args.out} holds {written} triggers, not {expected}: nothing deleted")
    for folder in args.delete:
        shutil.rmtree(folder, ignore_errors=True)
        print(f"removed {folder}")


if __name__ == "__main__":
    main()
