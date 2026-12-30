"""
Run Omicron on a folder of frames inside one job (run_chunk.sh), the way omicron-process (pyomicron) would run it as a
DAG: the same parameter file, written by pyomicron's own code from omicron_production.ini, and the same calls,
``omicron <start> <end> <parameters> strict``, on the same pieces of each frame. One difference: Omicron writes HDF5
only (production also writes ROOT and XML), the only format pack_triggers.py reads.

Needs pyomicron and Omicron: the igwn environment.

    python run_omicron.py injections/frames --ini omicron_production.ini --out-dir omicron_out
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np
from omicron.data import write_cache
from omicron.parameters import OmicronParameters

MAX_CHUNKS_PER_JOB = 4  # omicron-process's default --max-chunks-per-job, which launch_omicron.sh kept
# a choice: run 4 found at most ~2 % of stretches leaving science mode (25 Dec 2026), so over 10 % of pieces
# failing is no longer bad data but a broken machine or setup
MAX_FAILED_FRACTION = 0.1


def frame_segment(frame: Path) -> tuple:
    """Return a frame's GPS [start, end) from its name, ``<obs>-<type>-<gps>-<duration>.gwf``."""
    _, _, gps, duration = frame.stem.split("-")
    return int(gps), int(gps) + int(duration)


def write_parameters(ini: Path, section: str, cache: Path, out_dir: Path, path: Path) -> OmicronParameters:
    """Write Omicron's parameter file as omicron-process does, and return it.

    Parameters
    ----------
    ini : Path
        pyomicron's configuration (omicron_production.ini).
    section : str
        Its channel group, e.g. "GW".
    cache : Path
        The frame cache.
    out_dir : Path
        Where Omicron writes its triggers (it adds a folder per channel).
    path : Path
        The parameter file to write.
    """
    # version=None: pyomicron asks the omicron on PATH (omicron version), as omicron-process does
    parameters = OmicronParameters.from_channel_list_config(str(ini), section, version=None)
    parameters.validate()
    parameters.set("OUTPUT", "DIRECTORY", str(out_dir))
    parameters.set("OUTPUT", "FORMAT", "hdf5")
    parameters.set("DATA", "FFL", str(cache))
    with open(path, "w") as file:
        parameters.write(file)
    return parameters


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("frames", type=Path, nargs="?", help="folder of .gwf frames (each frame one segment)")
    parser.add_argument("--cache", type=Path,
                        help="instead of frames: frame paths, one per line (control.lcf, make_injections.py --gaps)")
    parser.add_argument("--segments", type=Path, help="the segments to analyse (segments.txt): needed with --cache; "
                        "with frames, instead of each whole frame")
    parser.add_argument("--ini", type=Path, required=True)
    parser.add_argument("--section", default="GW")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.cache:
        # the control of the real-noise calibration: the original frames at the injected frames' times
        # control.lcf lists the frame paths; Omicron gets them in pyomicron's own cache format, as the frames below
        paths = [line.strip() for line in args.cache.read_text().splitlines() if line.strip()]
        cache = out_dir / "frames.lcf"
        write_cache(paths, cache)
        segments = [(int(start), int(end)) for start, end in np.loadtxt(args.segments, ndmin=2)]
    else:
        frames = sorted(path.resolve() for path in args.frames.glob("*.gwf"))
        if not frames:
            raise FileNotFoundError(f"no frames in {args.frames}")
        cache = out_dir / "frames.lcf"
        write_cache([str(frame) for frame in frames], cache)
        segments = [frame_segment(frame) for frame in frames]
        if args.segments:
            segments = [(int(start), int(end)) for start, end in np.loadtxt(args.segments, ndmin=2)]
    parameter_file = out_dir / "parameters.txt"
    parameters = write_parameters(args.ini, args.section, cache, out_dir, parameter_file)

    # make_injections.py leaves a gap between frames, so each frame is a data segment of its own, as in
    # omicron-process, which then splits it into jobs of at most MAX_CHUNKS_PER_JOB chunks
    pieces = []
    for start, end in segments:
        pieces += parameters.distribute_segment(start, end, nperjob=MAX_CHUNKS_PER_JOB)
    failed = []
    for piece in pieces:
        command = ["omicron", str(piece[0]), str(piece[1]), str(parameter_file), "strict"]
        print(" ".join(command), flush=True)
        if subprocess.run(command, check=False).returncode != 0:
            failed.append(piece)
            print(f"omicron failed on {piece[0]}-{piece[1]}: skipped", flush=True)
    # a piece that breaks Omicron (a lock loss in real strain: over 100 kHz of triggers) costs one glitch, not the
    # chunk; match_triggers.py --segments drops those stretches. Many failures mean a broken machine or setup instead
    # (e.g. ROOT's bus error at start-up): then fail, so DAGMan runs the node again elsewhere
    (out_dir / "failed_segments.txt").write_text("".join(f"{start} {end}\n" for start, end in failed))
    if len(failed) > MAX_FAILED_FRACTION * len(pieces):
        raise RuntimeError(f"omicron failed on {len(failed)} of {len(pieces)} pieces")


if __name__ == "__main__":
    main()
