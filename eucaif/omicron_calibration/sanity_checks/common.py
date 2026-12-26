"""Paths and helpers shared by the run-4 sanity checks (run on ldas-osg, in the igwn environment)."""

import os
import sys
from pathlib import Path

import yaml

# the run to check: run5_real unless CALIBRATION_RUN names another (e.g. CALIBRATION_RUN=run4_real python ...)
RUN_NAME = os.environ.get("CALIBRATION_RUN", "run5_real")
RUN = Path("/scratch/melissa.lopez/calibration") / RUN_NAME  # launch_real.sh's chunks and frames
DQ_WORK = Path("/scratch/melissa.lopez/dq_work")  # get_dq_segments.py's science segments
PRELIM = Path.home() / "GANs/omicron_calibration" / f"{RUN_NAME}_prelim"  # prelim_match.py's results
CALIBRATION = Path(__file__).resolve().parent.parent
CONFIG = CALIBRATION / "sage_v2_calibration_corrected.yaml"
# s per frame, as select_gaps.py and make_injections.py: runs 4 and 5 had 124 s frames, later runs 224 s
STRETCH = 124 if RUN_NAME in ("run4_real", "run5_real") else 224
# s from the frame's start whose ASD set the glitch's SNR (make_injections.py): all of it in runs 4 and 5
ANALYSED = 124 if RUN_NAME in ("run4_real", "run5_real") else 184
MIN_WINDOW = 0.1  # s, match_triggers.py's default --min-window

# match_triggers.py sits one folder up: import its trigger reading and matching instead of copying them
sys.path.insert(0, str(CALIBRATION))


def class_durations() -> dict:
    """Return each class's duration in seconds from the calibration config."""
    classes = yaml.safe_load(CONFIG.read_text())["classes"]
    durations = {}
    for name, settings in classes.items():
        durations[name] = settings["duration"]
    return durations


def segment_files(set_name: str) -> list:
    """Return the science-segment files of a set <run>_<ifo>: O3a and O3b, or O4a and O4b."""
    run, ifo = set_name.split("_")
    return sorted(str(path) for path in DQ_WORK.glob(f"{run}?_{ifo}/dq_segments_*.csv"))
