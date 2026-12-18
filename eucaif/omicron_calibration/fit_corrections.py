"""
The omicron_ratio of each class (GlitchPopulation, README.md Section 7): the measured k_bar with Omicron
(match_triggers.py's calibration.json) and the predicted kappa of one ideal tile (tile_ratio.py, its column "r"),
combined. k_bar is a class's ratio Omicron SNR / optimal SNR (the mean of its bin medians), kappa one glitch's ratio
without noise.

1. Efficiency. The ideal tile is an upper bound of Omicron's kappa: its tiles are spaced, so it loses up to 11% of
   the SNR (mismatch-max 0.2). Per class, eta = measured k_bar / median predicted kappa, both for glitches whose SNR
   counts everything (no low-frequency cut, as the calibration run made them). It is the class's own: short
   broadband glitches lose more to the spacing (eta ~0.9) than extended ones, whose loudest of many tiles noise also
   lifts (eta ~1). --calibration-f-low gives the cut of the calibration run (0, the default: none, as the first run;
   10 for the run made as v2.4's data), and the model rows with that cut are the ones compared.
2. Correction. What SAGE's datasets need is k_bar for glitches band-limited above --f-low (glitch_f_low, 10 Hz). If
   the calibration run used the same cut this is simply its measured k_bar (eta times the same prediction); the
   first calibration run did not: k_bar = eta * median predicted kappa with the cut, at most 1. Where the cut changes
   nothing, that is the measured k_bar. A constant for most classes; for the classes in TABLES, a table against a
   parameter (eta times the median predicted kappa in log-spaced bins of it with at least MIN_PER_BIN glitches),
   because k_bar changes with it.

Writes omicron_ratios.yaml (each class's omicron_ratio, for a population config), corrections.json and the
figures model_vs_measured.png and ratio_vs_parameter.png.

Usage, from the SAGE repo root:
    python eucaif/omicron_calibration/fit_corrections.py tile_ratio.csv results/calibration.json --out-dir corrections
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # after choosing the backend
import numpy as np
import pandas as pd
import yaml

SNR_FROM = 12.0  # optimal SNR above which match_triggers.py's medians give k_bar (plot_fits.py)
TABLES = {"GaussianBlip": "tau", "WhiteNoiseBurst": "tau"}  # classes whose k_bar changes with a parameter
N_BINS = 8
MIN_PER_BIN = 3
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def measured_k_bar(summary: dict) -> float:
    """Return the mean of a class's median ratios from optimal SNR SNR_FROM up (calibration.json)."""
    return float(np.mean([b["ratio_median"] for b in summary["bins"]
                          if b["optimal_snr"][0] >= SNR_FROM and b["ratio_median"]]))


def parameter_table(rows: pd.DataFrame, parameter: str, efficiency: float) -> list:
    """Return [[parameter, k_bar], ...]: eta times the median predicted kappa in log-spaced bins of the parameter (the
    parameter is often drawn uniformly, so equal-count bins would leave its low end out)."""
    edges = np.geomspace(rows[parameter].min(), rows[parameter].max() * (1 + 1e-9), N_BINS + 1)
    points = []
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = rows[(rows[parameter] >= low) & (rows[parameter] < high)]
        if len(in_bin) < MIN_PER_BIN:
            continue
        ratio = min(1.0, float(efficiency * in_bin["r"].median()))  # the bound
        points.append([float(np.exp(np.log(in_bin[parameter]).median())), ratio])
    return points


def plot_model_vs_measured(path: Path, table: pd.DataFrame) -> None:
    """Measured k_bar against the predicted kappa without cut, one point per class, with eta's lines."""
    fig, axis = plt.subplots(figsize=(5.4, 5))
    line = np.array([0.3, 1.05])
    axis.plot(line, line, color=MUTED, lw=1, ls="--", label="measured = predicted")
    eta = table["eta"].median()
    axis.plot(line, eta * line, color=ORANGE, lw=1.5, label=f"measured = {eta:.2f} x predicted (median eta)")
    axis.scatter(table["predicted_as_measured"], table["measured"], s=50, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
    for name, row in table.iterrows():
        left = name == "Ringdown"  # it sits next to GaussianBlip
        axis.annotate(name, (row["predicted_as_measured"], row["measured"]), xytext=(-6 if left else 6, -3),
                      textcoords="offset points", fontsize=8, color=INK, ha="right" if left else "left")
    axis.set(xlim=(0.3, 1.05), ylim=(0.3, 1.05),
             xlabel="predicted $\\kappa$, one ideal tile (cut as the calibration run)",
             ylabel="measured $\\bar k$, Omicron (SNR 12-200)")
    axis.grid(color=GRID, lw=0.6)
    axis.legend(fontsize=8, frameon=False, loc="upper left")
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tables(path: Path, model: pd.DataFrame, corrections: dict, efficiency: dict) -> None:
    """Predicted kappa (times eta) against the parameter, for each cut in the model, and the tables."""
    fig, axes = plt.subplots(1, len(TABLES), figsize=(5.2 * len(TABLES), 4.2), squeeze=False)
    for axis, (name, parameter) in zip(axes[0], TABLES.items()):
        for f_low in sorted(model["f_low"].unique()):
            colour, label = (MUTED, "no cut") if f_low == 0 else (BLUE, f"above {f_low:g} Hz")
            rows = model[(model["cls"] == name) & (model["f_low"] == f_low)]
            axis.scatter(rows[parameter], efficiency[name] * rows["r"], s=10, color=colour, lw=0, label=label)
        points = np.array(corrections[name]["parameter_table"]["points"])
        axis.plot(points[:, 0], points[:, 1], color=ORANGE, lw=2, marker="o", ms=5, label="omicron_ratio table")
        axis.set(xscale="log", ylim=(0, 1.05), xlabel=parameter,
                 ylabel=f"$\\kappa$ (predicted x eta = {efficiency[name]:.2f})",
                 title=name)
        axis.grid(color=GRID, lw=0.6)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0][0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="csv of tile_ratio.py")
    parser.add_argument("calibration", help="calibration.json of match_triggers.py (the run without a cut)")
    parser.add_argument("--calibration-f-low", type=float, default=0.0,
                        help="Hz: the cut of the calibration run's glitches (0: none)")
    parser.add_argument("--f-low", type=float, default=10.0, help="Hz: the datasets' glitch_f_low")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = pd.read_csv(args.model)
    summary = json.loads(Path(args.calibration).read_text())

    rows = []
    for name in sorted(set(model["cls"]) & set(summary)):
        of_class = model[model["cls"] == name]
        rows.append(dict(cls=name, measured=measured_k_bar(summary[name]),
                         predicted_as_measured=of_class[of_class["f_low"] == args.calibration_f_low]["r"].median(),
                         predicted_cut=of_class[of_class["f_low"] == args.f_low]["r"].median()))
    table = pd.DataFrame(rows).set_index("cls")
    table["eta"] = table["measured"] / table["predicted_as_measured"]
    median_eta = float(table["eta"].median())
    print(table.round(3).to_string())
    print(f"median eta {median_eta:.3f}")

    efficiency = {name: float(table.loc[name, "eta"]) for name in table.index}
    corrections, ratios = {}, {}
    for name in table.index:
        cut = model[(model["cls"] == name) & (model["f_low"] == args.f_low)]
        entry = {"measured": float(table.loc[name, "measured"]), "calibration_f_low": args.calibration_f_low, "eta": float(table.loc[name, "eta"]),
                 "constant": round(min(1.0, float(efficiency[name] * cut["r"].median())), 3)}
        if name in TABLES:
            points = [[float(f"{x:.4g}"), round(r, 3)] for x, r in parameter_table(cut, TABLES[name], efficiency[name])]
            entry["parameter_table"] = {"parameter": TABLES[name], "points": points}
            ratios[name] = entry["parameter_table"]
        else:
            ratios[name] = entry["constant"]
        corrections[name] = entry
    (out / "corrections.json").write_text(json.dumps({"median_eta": median_eta, "classes": corrections}, indent=1))
    (out / "omicron_ratios.yaml").write_text(yaml.safe_dump({"omicron_ratio": ratios}, sort_keys=True))
    plot_model_vs_measured(out / "model_vs_measured.png", table)
    plot_tables(out / "ratio_vs_parameter.png", model, corrections, efficiency)
    print(yaml.safe_dump({"omicron_ratio": ratios}, sort_keys=True))


if __name__ == "__main__":
    main()
