"""
Match Omicron's (or sgnax's) triggers to SAGE's injections (make_injections.py) and measure, class by class, how
Omicron's SNR relates to SAGE's optimal SNR, and from what optimal SNR Omicron finds a glitch at all. sgnax's files
(one group per channel, the snax layout) are read like Omicron's: its Q-transform search has the same tiles and SNR.

Each injection is matched to the loudest Omicron trigger whose peak time lies within ``window`` of it: half the
class's glitch duration in the population config, at least ``--min-window`` s. Gaussian noise also makes
triggers above Omicron's threshold, so the same search at times halfway between injections, where nothing was
injected, measures how often a match is noise: the contamination, worst for the faintest injections.

Per class: the share of injections found, per optimal-SNR bin; for those found, the median and 16-84 % range of
Omicron SNR / optimal SNR per bin, and a power law Omicron SNR = a * optimal SNR**b (least squares in log-log).

``--reference omicron_snr_target`` (the check of a correction, make_injections.py --omicron-target): the SNR
everything is compared with is the Omicron SNR each glitch should have, so the ratios should be 1. The columns keep
their names (``optimal_snr`` then holds the target; the true optimal SNR is kept as ``true_optimal_snr``).

Output (``--out-dir``): matched.csv (every injection, with its trigger if found), calibration.json, and
calibration.png.

Usage, from the SAGE repo root (Omicron's HDF5 trigger files, e.g. under omicron-process's output directory):

    python3 eucaif/omicron_calibration/match_triggers.py omicron_calibration/injections.csv \\
        "omicron_calibration/datarun/triggers/L1:SAGE-INJ_STRAIN/*.h5" --out-dir omicron_calibration
"""

import argparse
import glob
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

SNR_EDGES = (5.0, 8.0, 12.0, 20.0, 40.0, 80.0, 200.0)
DEFAULT_CONFIG = "eucaif/v2/sage_analytic_glitches.yaml"
# the real-noise stretch and the glitch's place in it, in seconds (select_gaps.py, make_injections.py)
STRETCH = 224
GLITCH_OFFSET = 152


def read_file(path: str) -> list:
    """Return the trigger tables (time, snr, frequency) of one HDF5 file: Omicron's (one 'triggers' table) or
    sgnax's (one group per channel, one structured dataset per cadence epoch, the snax layout)."""
    with h5py.File(path, "r") as f:
        if "triggers" in f:                                       # Omicron
            datasets = [f["triggers"][:]]
        else:                                                     # sgnax: every channel's every epoch
            datasets = [group[name][:] for group in f.values() if isinstance(group, h5py.Group) for name in group]
    tables = []
    for triggers in datasets:
        names = triggers.dtype.names
        time = triggers["time"] if "time" in names else (triggers["tstart"] + triggers["tend"]) / 2
        tables.append(pd.DataFrame({"time": time, "snr": triggers["snr"], "frequency": triggers["frequency"]}))
    return tables


def read_triggers(patterns: list) -> pd.DataFrame:
    """Return every trigger's peak time, SNR and frequency from Omicron or sgnax HDF5 files."""
    tables = []
    for path in sorted({p for pattern in patterns for p in glob.glob(pattern)}):
        tables += read_file(path)
    if not tables:
        raise FileNotFoundError(f"no trigger files in {patterns}")
    return pd.concat(tables).sort_values("time").reset_index(drop=True)


def loudest_near(times: np.ndarray, triggers: pd.DataFrame, windows: np.ndarray) -> pd.DataFrame:
    """Return, for each time, the loudest trigger within its window (NaN where there is none)."""
    order = triggers["time"].to_numpy()
    first = np.searchsorted(order, times - windows, side="left")
    last = np.searchsorted(order, times + windows, side="right")
    rows = []
    for start, stop in zip(first, last):
        if stop > start:
            best = start + int(np.argmax(triggers["snr"].to_numpy()[start:stop]))
            rows.append(triggers.iloc[best][["time", "snr", "frequency"]].to_numpy())
        else:
            rows.append([np.nan, np.nan, np.nan])
    return pd.DataFrame(rows, columns=["trigger_time", "omicron_snr", "trigger_frequency"])


def class_summary(rows: pd.DataFrame, contamination: float) -> dict:
    """Return one class's efficiency and SNR ratio per optimal-SNR bin, and a power-law fit."""
    found = rows["omicron_snr"].notna()
    bins = np.digitize(rows["optimal_snr"], SNR_EDGES[1:-1])
    per_bin = []
    for number in range(len(SNR_EDGES) - 1):
        in_bin = bins == number
        ratio = (rows["omicron_snr"] / rows["optimal_snr"])[in_bin & found]
        per_bin.append({
            "optimal_snr": [SNR_EDGES[number], SNR_EDGES[number + 1]],
            "injections": int(in_bin.sum()),
            "found": float(found[in_bin].mean()) if in_bin.any() else None,
            "ratio_median": float(ratio.median()) if len(ratio) else None,
            "ratio_16_84": [float(ratio.quantile(0.16)), float(ratio.quantile(0.84))] if len(ratio) > 2 else None,
        })
    fit = None
    if found.sum() > 5:
        b, log_a = np.polyfit(np.log(rows["optimal_snr"][found]), np.log(rows["omicron_snr"][found]), 1)
        fit = {"a": float(np.exp(log_a)), "b": float(b)}
    return {"injections": len(rows), "found": float(found.mean()), "contamination": contamination,
            "bins": per_bin, "power_law": fit}


def plot(path: Path, matched: pd.DataFrame, summary: dict) -> None:
    """Plot Omicron SNR against optimal SNR per class, and the share found per optimal-SNR bin."""
    classes = list(summary)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    line = np.geomspace(SNR_EDGES[0], SNR_EDGES[-1], 50)
    left.plot(line, line, color="0.6", lw=1, label="Omicron = optimal")
    for number, name in enumerate(classes):
        rows = matched[(matched["cls"] == name) & matched["omicron_snr"].notna()]
        left.scatter(rows["optimal_snr"], rows["omicron_snr"], s=6, alpha=0.5, color=f"C{number}", label=name)
        centres = [np.sqrt(b["optimal_snr"][0] * b["optimal_snr"][1]) for b in summary[name]["bins"]]
        found = [np.nan if b["found"] is None else b["found"] for b in summary[name]["bins"]]
        right.plot(centres, found, marker="o", color=f"C{number}", label=name)
    left.set(xscale="log", yscale="log", xlabel="optimal SNR (SAGE)", ylabel="Omicron SNR",
             title="Omicron SNR of found injections")
    right.set(xscale="log", ylim=(0, 1.05), xlabel="optimal SNR (SAGE)", ylabel="share found by Omicron",
              title="Omicron's efficiency (threshold SNR 5)")
    left.legend(fontsize=7, markerscale=2)
    right.legend(fontsize=7)
    for axis in (left, right):
        axis.grid(color="0.9")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("injections", help="injections.csv of make_injections.py")
    parser.add_argument("triggers", nargs="+", help="Omicron HDF5 trigger files (globs allowed)")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="the population (each class's glitch duration)")
    parser.add_argument("--min-window", type=float, default=0.25, help="s, least matching window")
    parser.add_argument("--reference", default="optimal_snr",
                        help="injections.csv column to compare Omicron's SNR with (omicron_snr_target: the check)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--segments", nargs="+", help="real noise: dq_data's science segments (dq_segments_*.csv); an "
                        "injection whose stretch is not inside one of them is dropped (it may hold a lock loss)")
    parser.add_argument("--control", nargs="*", help="real noise: the control's trigger files (Omicron on the original "
                        "strain); a match there at an injection's time is noise. Given without files: not measured")
    return parser.parse_args()


def stretch_inside_segments(injections: pd.DataFrame, segment_files: list) -> np.ndarray:
    """Return, for each injection, whether its stretch lies inside one science segment.

    The stretch is the one select_gaps.py chose: STRETCH seconds starting at floor(gap centre) - GLITCH_OFFSET. The
    gaps are inside dq_data's segments, but a stretch around a gap near a segment's edge can reach past it (run 4's
    O3 C00 and V1 frames exist out of observing too: a lock loss broke Omicron there, 25 Dec 2026).
    """
    segments = pd.concat([pd.read_csv(path) for path in segment_files]).sort_values("start_time").to_numpy()
    centres = (injections["gap_start"].to_numpy() + injections["gap_end"].to_numpy()) / 2
    starts = np.floor(centres) - GLITCH_OFFSET
    # the last segment starting at or before each stretch is the only one that can hold it
    index = np.searchsorted(segments[:, 0], starts, side="right") - 1
    candidate = segments[index.clip(0)]
    return (index >= 0) & (starts >= candidate[:, 0]) & (starts + STRETCH <= candidate[:, 1])


def main():
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    injections = pd.read_csv(args.injections)
    if args.segments:
        inside = stretch_inside_segments(injections, args.segments)
        injections[~inside].to_csv(out / "dropped_outside_segments.csv", index=False)
        print(f"{(~inside).sum()} of {len(injections)} injections dropped: stretch not inside a science segment")
        injections = injections[inside].reset_index(drop=True)
    if args.reference != "optimal_snr":                      # compare with the target: the rest stays as it is
        injections["true_optimal_snr"] = injections["optimal_snr"]
        injections["optimal_snr"] = injections[args.reference]
        print(f"reference: {args.reference} (in the optimal_snr columns)")
    triggers = read_triggers(args.triggers)
    durations = {name: c["duration"] for name, c in yaml.safe_load(Path(args.config).read_text())["classes"].items()}
    windows = np.array([max(args.min_window, durations[cls] / 2) for cls in injections["cls"]])
    matched = pd.concat([injections, loudest_near(injections["gps"].to_numpy(), triggers, windows)], axis=1)
    matched.to_csv(out / "matched.csv", index=False)
    if args.control is None:
        # Gaussian noise: halfway between consecutive injections of a frame nothing was injected, a match there is noise
        spacing = np.median(np.diff(np.sort(injections["gps"].to_numpy())))
        empty = loudest_near(injections["gps"].to_numpy() + spacing / 2, triggers, windows)
    elif args.control:
        # real noise (one glitch per frame): the original strain at the injection's time, without the glitch
        empty = loudest_near(injections["gps"].to_numpy(), read_triggers(args.control), windows)
    else:
        empty = pd.DataFrame({"omicron_snr": np.full(len(injections), np.nan)})  # not measured: NaN below
    summary = {}
    for name in sorted(injections["cls"].unique()):
        of_class = (injections["cls"] == name).to_numpy()
        contamination = float(empty["omicron_snr"][of_class].notna().mean())
        if args.control == []:
            contamination = float("nan")
        summary[name] = class_summary(matched[of_class].reset_index(drop=True), contamination)
    (out / "calibration.json").write_text(json.dumps(summary, indent=1))
    plot(out / "calibration.png", matched, summary)
    print(f"{len(triggers)} triggers, {len(injections)} injections")
    print(f"{'class':18s} {'found':>6s} {'noise':>6s}  {'Omicron/optimal median per bin ' + str(SNR_EDGES):s}  power law")
    for name, s in summary.items():
        ratios = " ".join("  -  " if b["ratio_median"] is None else f"{b['ratio_median']:.2f}" for b in s["bins"])
        fit = s["power_law"]
        law = "" if fit is None else f"{fit['a']:.2f} x^{fit['b']:.2f}"
        print(f"{name:18s} {s['found']:6.2f} {s['contamination']:6.2f}  {ratios}  {law}")


if __name__ == "__main__":
    main()
