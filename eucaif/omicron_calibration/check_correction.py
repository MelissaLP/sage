"""
Run 3's check of the correction: is Omicron's SNR the target T, within the spread run 2 predicts?

Run 3 injects each glitch at the optimal SNR rho = T / k_bar, with k_bar the class's ratio measured with Omicron in
run 2 (omicron_ratio in sage_v2_calibration_corrected.yaml). In matched.csv, ``optimal_snr`` is then T and
``true_optimal_snr`` the injected rho. With the model of fit_ratio.py, rho_hat = kappa T / k_bar + n, so

    rho_hat / T ~ N(mu, (s_kappa / k_bar)^2 + 1 / T^2),

with mu = k_bar_pipeline / k_bar (1 for Omicron, k_bar_sgnax / k_bar_Omicron for sgnax, which got Omicron's
correction) and s_kappa the pipeline's spread of run 2. The standardised residuals

    z = (rho_hat / T - mu) / sqrt((s_kappa / k_bar)^2 + 1 / T^2)

should be N(0, 1). The glitches used are those of fit_ratio.py: found, T >= SNR_FROM (12) and the same cut on
neighbours' triggers, k = rho_hat / rho <= K_MAX, that is rho_hat / T <= K_MAX / k_bar.

Output (``--out-dir``): correction_fit.json (per pipeline and class: mu, n, the median of rho_hat / T, the mean and
standard deviation of z, the share of |z| < 2), correction_violins.png (fit_ratio.py's split violins of z) and
before_after.png: rho_hat / T per class for the same glitches, a split violin (first pipeline left, second right),
each half overlaying before the correction (run 2, injected at rho = T, so rho_hat / T = k; grey) and after it
(run 3, injected at T / k_bar; the pipeline's colour).

Usage, from the SAGE repo root:
    python eucaif/omicron_calibration/check_correction.py run3/results_omicron/matched.csv \
        run3/results_sgnax/matched.csv --pipeline Omicron sgnax --run2-fit results_fit/ratio_fit.json \
        --run2-matched run2/results_omicron/matched.csv run2/results_sgnax/matched.csv --out-dir results_check
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # after choosing the backend
import numpy as np
import pandas as pd
from fit_ratio import GRID_GREY, K_MAX, classes_by_ratio, figure, half_violin
from plot_fits import INK, PIPELINE_COLOURS, SCIENCE_STYLE, SNR_FROM


def ratios_to_target(rows: pd.DataFrame, ratio_limit: float) -> tuple:
    """Return the targets T and the ratios rho_hat / T of a class's found glitches with T >= SNR_FROM.

    ``optimal_snr`` is T: in run 2 the injected SNR, in run 3 the target. Ratios above ratio_limit (neighbours'
    triggers) are left out.
    """
    found = rows["omicron_snr"].notna()
    loud = rows[found & (rows["optimal_snr"] >= SNR_FROM)]
    target = loud["optimal_snr"].to_numpy()
    ratio_to_target = (loud["omicron_snr"] / loud["optimal_snr"]).to_numpy()
    kept = ratio_to_target <= ratio_limit
    return target[kept], ratio_to_target[kept]


def class_residuals(rows: pd.DataFrame, pipeline_fit: dict, omicron_k_bar: float) -> tuple:
    """Return one class's run-3 summary (a dict) and its standardised residuals z.

    pipeline_fit is the pipeline's run-2 fit of the class (ratio_fit.json: "r" is k_bar, "s_r" is s_kappa) and
    omicron_k_bar the correction run 3 used.
    """
    # the cut of run 2 on neighbours' triggers, k <= K_MAX, with k = (rho_hat / T) * k_bar
    target, ratio_to_target = ratios_to_target(rows, K_MAX / omicron_k_bar)

    expected = pipeline_fit["r"] / omicron_k_bar
    sigma = np.sqrt((pipeline_fit["s_r"] / omicron_k_bar) ** 2 + 1 / target**2)
    residuals = (ratio_to_target - expected) / sigma
    summary = {
        "mu": expected,
        "n": len(residuals),
        "median_ratio_to_target": float(np.median(ratio_to_target)),
        "z_mean": float(residuals.mean()),
        "z_std": float(residuals.std(ddof=1)),
        "share_within_2": float(np.mean(np.abs(residuals) < 2)),
    }
    return summary, residuals


def before_after_figure(path: Path, names: list, before: dict, after: dict, labels: list) -> None:
    """Write rho_hat / T per class: a split violin, the first pipeline left and the second right, each half with
    before (grey) and after (the pipeline's colour) the correction overlaid.

    before and after map each pipeline and class to its ratios rho_hat / T.
    """
    plt.rcParams.update(SCIENCE_STYLE)
    fig, axis = plt.subplots(figsize=(13, 4.2))
    axis.axhline(1.0, color=INK, lw=0.7, ls="--", zorder=0)  # the target
    pipelines = labels[:2]  # a split violin has two halves
    for position, name in enumerate(names):
        for number, label in enumerate(pipelines):
            side = -1 if number == 0 else 1
            # before's marks near the centre line, after's further out, so that the two don't overlap
            half_violin(axis, before[label][name], position, side, GRID_GREY, mark_offset=0.09)
            half_violin(axis, after[label][name], position, side, PIPELINE_COLOURS[number], mark_offset=0.25)

    axis.set_xticks(range(len(names)), names, rotation=35, ha="right")
    axis.tick_params(axis="x", which="minor", bottom=False, top=False)
    # up to 2.1: the corrected spread is the uncorrected one over k_bar, so the arches' 95 % reach ~1.9; only
    # ScatteredLightT3's thin tail of neighbours' triggers (up to ~3.4) runs past it
    axis.set(xlim=(-0.55, len(names) - 0.45), ylim=(0.0, 2.1), ylabel="$\\hat\\rho / T$")
    axis.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])

    handles = [matplotlib.patches.Patch(color=GRID_GREY, alpha=0.3, label="Before: injected at $\\rho = T$ (run 2)")]
    sides = ["left", "right"]
    for number, label in enumerate(pipelines):
        handles.append(matplotlib.patches.Patch(color=PIPELINE_COLOURS[number], alpha=0.3,
                                                label=f"After, {label} ({sides[number]})"))
    handles.append(plt.Line2D([], [], color=GRID_GREY, lw=1.2, marker="o", ms=4.5, label="Mean; central 95 %"))
    handles.append(plt.Line2D([], [], color=INK, lw=0.7, ls="--", label="Target: $\\hat\\rho = T$"))
    axis.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles), fontsize=8,
                borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=150)


def main() -> None:
    """Write the run-3 summary and violins."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("matched", nargs="+", help="run 3's matched.csv of match_triggers.py, one per pipeline")
    parser.add_argument("--pipeline", nargs="+", required=True, help="the pipelines' names, as in --run2-fit")
    parser.add_argument("--run2-fit", required=True, help="ratio_fit.json of fit_ratio.py on run 2")
    parser.add_argument("--run2-matched", nargs="+", required=True,
                        help="run 2's matched.csv, one per pipeline in the same order: the glitches before correction")
    parser.add_argument("--correction-pipeline", default="Omicron", help="whose k_bar run 3 was corrected with")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run2 = json.loads(Path(args.run2_fit).read_text())
    corrections = run2[args.correction_pipeline]
    summaries = {}
    residuals = {}
    before = {}
    after = {}
    for path, run2_path, label in zip(args.matched, args.run2_matched, args.pipeline):
        run2_table = pd.read_csv(run2_path)
        table = pd.read_csv(path)
        summaries[label] = {}
        residuals[label] = {}
        before[label] = {}
        after[label] = {}
        for name in sorted(table["cls"].unique()):
            rows = table[table["cls"] == name]
            summary, class_z = class_residuals(rows, run2[label][name], corrections[name]["r"])
            summaries[label][name] = summary
            residuals[label][name] = class_z
            k_bar = corrections[name]["r"]
            after[label][name] = ratios_to_target(rows, K_MAX / k_bar)[1]
            # before the correction rho = T, so rho_hat / T is k and run 2's cut k <= K_MAX applies as is
            before[label][name] = ratios_to_target(run2_table[run2_table["cls"] == name], K_MAX)[1]
            print(f"{label:8s} {name:20s} mu {summary['mu']:.3f}  median rho_hat/T "
                  f"{summary['median_ratio_to_target']:.3f}  z mean {summary['z_mean']:+.2f}  "
                  f"std {summary['z_std']:.2f}  |z| < 2: {summary['share_within_2']:.0%}")

    (out_dir / "correction_fit.json").write_text(json.dumps(summaries, indent=1))
    # the same order as run 2's violins, so the two figures compare class by class
    names = classes_by_ratio(run2[args.pipeline[0]])
    figure(out_dir / "correction_violins.png", names, residuals, args.pipeline)
    before_after_figure(out_dir / "before_after.png", names, before, after, args.pipeline)
    print("wrote", out_dir / "correction_violins.png", "and", out_dir / "before_after.png")


if __name__ == "__main__":
    main()
