"""
The spread of each class's SNR ratio around r: a Gaussian model, its fit and its normality tests, per class and
pipeline; and the corrected population config that injects at the optimal SNR target / r (the run that checks it).

Model
-----
For glitch i, rho_i is its injected optimal SNR, rho_hat_i the SNR of the pipeline's loudest trigger in its window
(match_triggers.py) and q_i = rho_hat_i / rho_i. Its loudest tile catches a share r_i of the glitch, which depends on
its shape, and the noise adds n_i with unit variance per quadrature (Robinet et al. 2020, Sec. 2), so for rho_i >> 1
rho_hat_i = r_i rho_i + n_i, n_i ~ N(0, 1), and

    q_i = r_i + n_i / rho_i.

Assuming r_i ~ N(r, s_r^2) within a class, q_i | rho_i ~ N(r, s_r^2 + 1 / rho_i^2): the noise term dominates for
faint glitches, s_r (the class's intrinsic spread) for loud ones.

- r is fixed: the class's r of match_triggers.py and plot_fits.py, the mean of the median ratios in the SNR bins from
  R_FROM (12) up, the number the correction uses. Only s_r is fitted, by maximum likelihood.
- The glitches used: found, rho_i >= R_FROM (below it the threshold keeps only those noise lifted) and q_i <= Q_MAX
  (1.5; above it the trigger is a neighbouring injection's: ScatteredLightT2/T3 with Omicron).
- Normality: the standardised residuals z_i = (q_i - r) / sqrt(s_r^2 + 1 / rho_i^2) should be N(0, 1). Tested with
  Shapiro-Wilk (W, and p: small p rejects normality) and Anderson-Darling (A^2 against its 5 % critical value; it
  weighs the tails more). Both test the shape only (they fit their own mean and scale), so a z centred off 0 or of
  the wrong width shows in its mean and standard deviation, which are reported too. Where the Gaussian fails (the
  arches, WhiteNoiseBurst: skewed), q05 and q95 are the honest spread.

The correction and what it predicts
-----------------------------------
For a target Omicron SNR T (Gravity Spy's), the glitch is injected at rho = T / r (make_injections.py
--omicron-target with the class's omicron_ratio = r). Then rho_hat = (r_i / r) T + n, so

    rho_hat / T ~ N(1, (s_r / r)^2 + 1 / T^2):

the median of rho_hat / T is 1 above T ~ 12 for every class, and its spread is s_r / r plus the noise term. For the
classes where the Gaussian fails the median is still 1 and the spread is (q05 / r, q95 / r).

The corrected config takes r from the first pipeline given (Omicron: Gravity Spy's SNRs are Omicron's).

Output (``--out-dir``): ratio_fit.json (per pipeline and class: r, s_r, n, the excluded, the tests, the mean and
standard deviation of z, q05, q95), ratio_fit.png (split violins of z per class, a half per pipeline, with each
one's Shapiro-Wilk p), and with ``--corrected-config`` the config with an omicron_ratio per class.

In the code, q_i is ``ratios``, rho_i ``optimal_snr``, r ``class_ratio``, s_r ``spread`` and z_i ``residuals``.

Usage, from the SAGE repo root:
    python eucaif/omicron_calibration/fit_ratio.py results_omicron/matched.csv results_sgnax/matched.csv \
        --pipeline Omicron sgnax --out-dir results_fit \
        --corrected-config eucaif/omicron_calibration/sage_v2_calibration_corrected.yaml
"""
import argparse
import json
import math
import re
from pathlib import Path

import matplotlib
import matplotlib.patches

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # after choosing the backend
import numpy as np
import pandas as pd
from match_triggers import class_summary
from plot_fits import INK, PIPELINE_COLOURS, R_FROM, SCIENCE_STYLE, class_r
from scipy import optimize, stats

DEFAULT_CONFIG = "eucaif/omicron_calibration/sage_v2_calibration.yaml"  # run 2's population
Q_MAX = 1.5  # above it the matched trigger is a neighbouring injection's, not the glitch's
Z_LIMIT = 5.0  # the violins clip z here: a few neighbours' triggers lie far beyond
GRID_GREY = "#999999"


def measure_class_ratio(rows: pd.DataFrame) -> float:
    """Return a class's r from its matched rows (match_triggers.py's bins, plot_fits.py's mean of their medians)."""
    summary = class_summary(rows.reset_index(drop=True), float("nan"))
    return class_r(summary["bins"])


def fit_spread(ratios: np.ndarray, optimal_snr: np.ndarray, class_ratio: float) -> float:
    """Return the s_r that maximises the likelihood of q_i ~ N(r, s_r^2 + 1 / rho_i^2), with r fixed."""

    def negative_log_likelihood(log_spread: float) -> float:
        """Minus the log-likelihood of all glitches for s_r = exp(log_spread)."""
        sigma = np.sqrt(np.exp(2 * log_spread) + 1 / optimal_snr**2)
        return -stats.norm.logpdf(ratios, class_ratio, sigma).sum()

    # fitted in log s_r, bounded from 1e-4 (noise only) to 1 (as large as the ratio itself)
    result = optimize.minimize_scalar(negative_log_likelihood, bounds=(math.log(1e-4), 0.0), method="bounded")
    return float(math.exp(result.x))


def normality_tests(residuals: np.ndarray) -> dict:
    """Return Shapiro-Wilk's W and p, and Anderson-Darling's A^2 with its 5 % critical value."""
    shapiro = stats.shapiro(residuals)
    anderson = stats.anderson(residuals, dist="norm")
    levels = list(anderson.significance_level)
    critical_5 = float(anderson.critical_values[levels.index(5.0)])
    return {
        "shapiro_w": float(shapiro.statistic),
        "shapiro_p": float(shapiro.pvalue),
        "anderson_a2": float(anderson.statistic),
        "anderson_critical_5": critical_5,
        "anderson_normal_5": bool(anderson.statistic < critical_5),
    }


def fit_class(rows: pd.DataFrame) -> tuple:
    """Return one class's fit (a dict for ratio_fit.json) and its standardised residuals z."""
    class_ratio = measure_class_ratio(rows)
    found = rows["omicron_snr"].notna()
    loud = rows[found & (rows["optimal_snr"] >= R_FROM)]
    ratios = (loud["omicron_snr"] / loud["optimal_snr"]).to_numpy()
    optimal_snr = loud["optimal_snr"].to_numpy()
    kept = ratios <= Q_MAX
    ratios = ratios[kept]
    optimal_snr = optimal_snr[kept]

    spread = fit_spread(ratios, optimal_snr, class_ratio)
    residuals = (ratios - class_ratio) / np.sqrt(spread**2 + 1 / optimal_snr**2)
    fit = {
        "r": class_ratio,
        "s_r": spread,
        "s_r_over_r": spread / class_ratio,
        "n": len(ratios),
        "excluded_above_q_max": int((~kept).sum()),
        "z_mean": float(residuals.mean()),
        "z_std": float(residuals.std(ddof=1)),
        "skewness": float(stats.skew(residuals)),
        "q05": float(np.quantile(ratios, 0.05)),
        "q95": float(np.quantile(ratios, 0.95)),
    }
    fit.update(normality_tests(residuals))
    return fit, residuals


def format_p(p_value: float) -> str:
    """Return a p-value short enough to print above a violin: two decimals, or its order of magnitude."""
    if p_value >= 0.01:
        return f"{p_value:.2f}"
    exponent = math.ceil(math.log10(p_value))
    return f"$<10^{{{exponent}}}$"


def half_violin(axis, residuals: np.ndarray, position: float, side: int, colour: str) -> None:
    """Draw the density of z as half a violin, left (side -1) or right (side +1) of position.

    The median and the 16th and 84th percentiles are marked: for N(0, 1) they are 0, -1 and +1.
    """
    clipped = np.clip(residuals, -Z_LIMIT, Z_LIMIT)
    body = axis.violinplot([clipped], positions=[position], widths=0.85, showextrema=False)["bodies"][0]
    # cut the symmetric violin in half by moving every vertex on the wrong side onto the centre line
    vertices = body.get_paths()[0].vertices
    if side < 0:
        vertices[:, 0] = np.minimum(vertices[:, 0], position)
    else:
        vertices[:, 0] = np.maximum(vertices[:, 0], position)
    body.set(facecolor=colour, edgecolor=colour, alpha=0.55, linewidth=0.8)
    for percentile, line_width in ((16, 0.6), (50, 1.4), (84, 0.6)):
        value = np.percentile(clipped, percentile)
        axis.plot([position, position + side * 0.32], [value, value], color=INK, lw=line_width)


def draw_normal_levels(axis) -> None:
    """Draw N(0, 1)'s median (dashed) and its 1 and 2 sigma levels (dotted), behind the violins."""
    axis.axhline(0, color=INK, lw=0.7, ls="--", zorder=0)
    for level in (-2, -1, 1, 2):
        axis.axhline(level, color=GRID_GREY, lw=0.7, ls=":", zorder=0)


def legend_handles(labels: list) -> list:
    """Return the legend entries: one colour per pipeline, the percentile marks and the N(0, 1) levels."""
    sides = ["left", "right"]
    handles = []
    for number in range(min(len(labels), 2)):
        label = f"{labels[number]} ({sides[number]})"
        handles.append(matplotlib.patches.Patch(color=PIPELINE_COLOURS[number], alpha=0.55, label=label))
    handles.append(plt.Line2D([], [], color=INK, lw=1.4, label="Median; 16th, 84th percentiles (thin)"))
    handles.append(plt.Line2D([], [], color=INK, lw=0.7, ls="--", label="$N(0, 1)$: 0, and $\\pm1$, $\\pm2$ (dotted)"))
    return handles


def figure(path: Path, names: list, residuals: dict, fits: dict, labels: list) -> None:
    """Write split violins of z per class (one half per pipeline) with each pipeline's Shapiro-Wilk p above."""
    plt.rcParams.update(SCIENCE_STYLE)
    fig, axis = plt.subplots(figsize=(13, 4.6))
    draw_normal_levels(axis)
    pipelines = labels[:2]  # a split violin has two halves
    for position, name in enumerate(names):
        for number, label in enumerate(pipelines):
            side = -1 if number == 0 else 1
            half_violin(axis, residuals[label][name], position, side, PIPELINE_COLOURS[number])
            # one row of p-values per pipeline above the violins
            row_height = Z_LIMIT + 1.0 - 0.6 * number
            axis.text(position, row_height, format_p(fits[label][name]["shapiro_p"]), ha="center", va="bottom",
                      fontsize=7)
    for number, label in enumerate(pipelines):
        row_height = Z_LIMIT + 1.0 - 0.6 * number
        axis.text(-0.65, row_height, f"{label} $p$", ha="right", va="bottom", fontsize=7)

    axis.set_xticks(range(len(names)), names, rotation=35, ha="right")
    axis.tick_params(axis="x", which="minor", bottom=False, top=False)
    axis.set_yticks(np.arange(-4, 5, 2))  # no ticks up in the rows of p-values
    axis.set(xlim=(-0.6, len(names) - 0.4), ylim=(-Z_LIMIT - 0.3, Z_LIMIT + 1.6),
             ylabel=f"Standardised residual $z$ (clipped at $\\pm{Z_LIMIT:g}$)")
    axis.legend(handles=legend_handles(labels), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8)
    axis.text(1.0, 1.0, "Top rows: Shapiro-Wilk $p$ of each pipeline", transform=axis.transAxes, ha="right",
              va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def write_corrected_config(source: Path, target: Path, ratios: dict) -> None:
    """Copy the config with each class's omicron_ratio added after its duration line, keeping the comments."""
    lines = []
    current_class = None
    inserted = set()
    for line in source.read_text().splitlines():
        lines.append(line)
        header = re.match(r"^  (\w+):\s*$", line)
        if header:
            current_class = header.group(1)
        if current_class in ratios and re.match(r"^    duration:", line):
            lines.append(f"    omicron_ratio: {ratios[current_class]:.4f}  # fit_ratio.py: r of run 2 (Omicron)")
            inserted.add(current_class)
    missing = set(ratios) - inserted
    if missing:
        raise ValueError(f"no duration line found for {sorted(missing)} in {source}")
    note = (f"# {target.name}: {source.name} with each class's omicron_ratio,\n"
            "# r measured with Omicron in run 2 (fit_ratio.py). For the run that checks the correction:\n"
            "# make_injections.py --omicron-target injects at the optimal SNR target / omicron_ratio, so Omicron's\n"
            "# SNR should come out at the target (launch_all.sh ... target).\n#\n")
    target.write_text(note + "\n".join(lines) + "\n")


def classes_by_ratio(fits: dict) -> list:
    """Return the class names ordered by r, highest first."""
    ratio_and_name = []
    for name, fit in fits.items():
        ratio_and_name.append((fit["r"], name))
    ratio_and_name.sort(reverse=True)
    names = []
    for _, name in ratio_and_name:
        names.append(name)
    return names


def print_table(names: list, fits: dict, labels: list) -> None:
    """Print each class's fit, one block of columns per pipeline."""
    header = f"{'class':19s}"
    columns = f"{'':19s}"
    for label in labels:
        header += f" {label:>44s}"
        columns += "   r     s_r  s_r/r  z std     W      p     A2 (5%)"
    print(header)
    print(columns)
    for name in names:
        cells = []
        for label in labels:
            fit = fits[label][name]
            cells.append(f"{fit['r']:6.3f} {fit['s_r']:6.3f} {fit['s_r_over_r']:5.3f} {fit['z_std']:5.2f} "
                         f"{fit['shapiro_w']:6.3f} {fit['shapiro_p']:6.1g} {fit['anderson_a2']:5.2f} "
                         f"({fit['anderson_critical_5']:.2f})")
        print(f"{name:19s} " + "   ".join(cells))


def main() -> None:
    """Fit every class of every pipeline, write the results, the figure and the corrected config."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("matched", nargs="+", help="matched.csv of match_triggers.py, one per pipeline (at most 2)")
    parser.add_argument("--pipeline", nargs="+", required=True, help="the pipelines' names, in the same order")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="the run's population, copied for the correction")
    parser.add_argument("--corrected-config", help="where to write the config with omicron_ratio (first pipeline's r)")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fits = {}
    residuals = {}
    for path, label in zip(args.matched, args.pipeline):
        table = pd.read_csv(path)
        fits[label] = {}
        residuals[label] = {}
        for name in sorted(table["cls"].unique()):
            fit, class_residuals = fit_class(table[table["cls"] == name])
            fits[label][name] = fit
            residuals[label][name] = class_residuals
    (out_dir / "ratio_fit.json").write_text(json.dumps(fits, indent=1))

    first = args.pipeline[0]
    names = classes_by_ratio(fits[first])
    figure(out_dir / "ratio_fit.png", names, residuals, fits, args.pipeline)
    print_table(names, fits, args.pipeline)
    if args.corrected_config:
        ratios = {}
        for name in names:
            ratios[name] = fits[first][name]["r"]
        write_corrected_config(Path(args.config), Path(args.corrected_config), ratios)
        print("wrote", args.corrected_config)


if __name__ == "__main__":
    main()
