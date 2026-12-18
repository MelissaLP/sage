"""
The spread of each class's SNR ratio around k_bar: a Gaussian model, its fit and its normality tests, per class and
pipeline; and the corrected population config that injects at the optimal SNR target / k_bar (the run that checks
it).

Model
-----
For glitch i, rho_i is its injected optimal SNR, rho_hat_i the SNR of the pipeline's loudest trigger in its window
(match_triggers.py) and k_i = rho_hat_i / rho_i its ratio. Its loudest tile catches a share kappa_i of the glitch,
which depends on its shape (k_i without noise), and the noise adds n_i with unit variance per quadrature (Robinet et
al. 2020, Sec. 2), so for rho_i >> 1 rho_hat_i = kappa_i rho_i + n_i, n_i ~ N(0, 1), and

    k_i = kappa_i + n_i / rho_i.

Assuming kappa_i ~ N(k_bar, s_kappa^2) within a class, k_i | rho_i ~ N(k_bar, s_kappa^2 + 1 / rho_i^2): the noise
term dominates for faint glitches, s_kappa (the class's intrinsic spread) for loud ones.

- k_bar is fixed: the class's ratio of match_triggers.py and plot_fits.py, the mean of the median k_i in the SNR bins
  from SNR_FROM (12) up (not the plain mean of the k_i), the number the correction uses. Only s_kappa is fitted, by
  maximum likelihood.
- The glitches used: found, rho_i >= SNR_FROM (below it the threshold keeps only those noise lifted) and
  k_i <= K_MAX (1.5; above it the trigger is a neighbouring injection's: ScatteredLightT2/T3 with Omicron).
- Normality: the standardised residuals z_i = (k_i - k_bar) / sqrt(s_kappa^2 + 1 / rho_i^2) should be N(0, 1).
  Tested with Shapiro-Wilk (W, and p: small p rejects normality) and Anderson-Darling (A^2 against its 5 % critical
  value; it weighs the tails more). Both test the shape only (they fit their own mean and scale), so a z centred off
  0 or of the wrong width shows in its mean and standard deviation, which are reported too. Where the Gaussian fails
  (the arches, WhiteNoiseBurst: skewed), the 5th and 95th percentiles of k (k05, k95) are the honest spread.

The correction and what it predicts
-----------------------------------
For a target Omicron SNR T (Gravity Spy's), the glitch is injected at rho = T / k_bar (make_injections.py
--omicron-target with the class's omicron_ratio = k_bar). Then rho_hat = (kappa_i / k_bar) T + n, so

    rho_hat / T ~ N(1, (s_kappa / k_bar)^2 + 1 / T^2):

the median of rho_hat / T is 1 above T ~ 12 for every class, and its spread is s_kappa / k_bar plus the noise term.
For the classes where the Gaussian fails the median is still 1 and the spread is (k05 / k_bar, k95 / k_bar).

The corrected config takes k_bar from the first pipeline given (Omicron: Gravity Spy's SNRs are Omicron's).

Output (``--out-dir``): ratio_fit.json (per pipeline and class: k_bar as "r", s_kappa as "s_r", n, the excluded, the
tests, the mean and standard deviation of z, k05 and k95 as "q05" and "q95"; the keys keep their first names so that
earlier outputs still read), ratio_fit.png (split violins of z per class, a half per pipeline, z clipped at
+-Z_LIMIT), and with ``--corrected-config`` the config with an omicron_ratio per class.

In the code, k_i is ``ratios``, rho_i ``optimal_snr``, k_bar ``class_ratio``, s_kappa ``spread`` and z_i
``residuals``.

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
from plot_fits import INK, PIPELINE_COLOURS, SCIENCE_STYLE, SNR_FROM, class_k_bar
from scipy import optimize, stats

DEFAULT_CONFIG = "eucaif/omicron_calibration/sage_v2_calibration.yaml"  # run 2's population
K_MAX = 1.5  # above it the matched trigger is a neighbouring injection's, not the glitch's
Z_LIMIT = 5.0  # the violins clip z here: a few neighbours' triggers lie far beyond
GRID_GREY = "#999999"


def measure_class_ratio(rows: pd.DataFrame) -> float:
    """Return a class's k_bar from its matched rows (match_triggers.py's bins, plot_fits.py's mean of their medians)."""
    summary = class_summary(rows.reset_index(drop=True), float("nan"))
    return class_k_bar(summary["bins"])


def fit_spread(ratios: np.ndarray, optimal_snr: np.ndarray, class_ratio: float) -> float:
    """Return the s_kappa that maximises the likelihood of k_i ~ N(k_bar, s_kappa^2 + 1 / rho_i^2), k_bar fixed."""

    def negative_log_likelihood(log_spread: float) -> float:
        """Minus the log-likelihood of all glitches for s_kappa = exp(log_spread)."""
        sigma = np.sqrt(np.exp(2 * log_spread) + 1 / optimal_snr**2)
        return -stats.norm.logpdf(ratios, class_ratio, sigma).sum()

    # fitted in log s_kappa, bounded from 1e-4 (noise only) to 1 (as large as the ratio itself)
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
    loud = rows[found & (rows["optimal_snr"] >= SNR_FROM)]
    ratios = (loud["omicron_snr"] / loud["optimal_snr"]).to_numpy()
    optimal_snr = loud["optimal_snr"].to_numpy()
    kept = ratios <= K_MAX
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


def half_violin(axis, residuals: np.ndarray, position: float, side: int, colour: str,
                mark_offset: float = 0.16) -> None:
    """Draw the density of z as half a violin, left (side -1) or right (side +1) of position.

    A dot marks the mean of z and a vertical line the central 95 % of the glitches (2.5th to 97.5th percentile): for
    N(0, 1) they are 0 and -1.96 to +1.96. The 95 % confidence interval of the mean, +-1.96 / sqrt(n), is about
    +-0.07 for n ~ 750 glitches, smaller than the dot, so it is not drawn.
    """
    clipped = np.clip(residuals, -Z_LIMIT, Z_LIMIT)
    body = axis.violinplot([clipped], positions=[position], widths=0.85, showextrema=False)["bodies"][0]
    # cut the symmetric violin in half by moving every vertex on the wrong side onto the centre line
    vertices = body.get_paths()[0].vertices
    if side < 0:
        vertices[:, 0] = np.minimum(vertices[:, 0], position)
    else:
        vertices[:, 0] = np.maximum(vertices[:, 0], position)
    # a pale fill, so that the marks in the full colour stand out on it
    body.set(facecolor=colour, edgecolor=colour, alpha=0.3, linewidth=0.8)
    # mark_offset from the centre line (by default the middle of the half), so that marks don't overlap
    mark_position = position + side * mark_offset
    low, high = np.percentile(residuals, [2.5, 97.5])
    axis.plot([mark_position, mark_position], [low, high], color=colour, lw=1.2)
    axis.plot(mark_position, residuals.mean(), "o", color=colour, ms=4.5)


def draw_normal_levels(axis) -> None:
    """Draw N(0, 1)'s mean (dashed) and +-2 (dotted, close to the +-1.96 that hold its central 95 %), behind."""
    axis.axhline(0, color=INK, lw=0.7, ls="--", zorder=0)
    for level in (-2, 2):
        axis.axhline(level, color=GRID_GREY, lw=0.8, ls=":", zorder=0)


def legend_handles(labels: list) -> list:
    """Return the legend entries: one colour per pipeline, the mean and 95 % marks and the N(0, 1) levels."""
    sides = ["left", "right"]
    handles = []
    for number in range(min(len(labels), 2)):
        label = f"{labels[number]} ({sides[number]})"
        handles.append(matplotlib.patches.Patch(color=PIPELINE_COLOURS[number], alpha=0.3, label=label))
    # in grey: the marks take each pipeline's colour
    handles.append(plt.Line2D([], [], color=GRID_GREY, lw=1.2, marker="o", ms=4.5, label="Mean; central 95 % of $z$"))
    handles.append(plt.Line2D([], [], color=INK, lw=0.7, ls="--", label="$N(0, 1)$: mean 0, and $\\pm2$ (dotted)"))
    return handles


def figure(path: Path, names: list, residuals: dict, labels: list) -> None:
    """Write split violins of z per class, one half per pipeline (the first two given)."""
    plt.rcParams.update(SCIENCE_STYLE)
    fig, axis = plt.subplots(figsize=(13, 3.6))
    draw_normal_levels(axis)
    pipelines = labels[:2]  # a split violin has two halves
    for position, name in enumerate(names):
        for number, label in enumerate(pipelines):
            side = -1 if number == 0 else 1
            half_violin(axis, residuals[label][name], position, side, PIPELINE_COLOURS[number])

    axis.set_xticks(range(len(names)), names, rotation=35, ha="right")
    axis.tick_params(axis="x", which="minor", bottom=False, top=False)
    axis.set_yticks(np.arange(-4, 5, 2))
    axis.set(xlim=(-0.55, len(names) - 0.45), ylim=(-Z_LIMIT - 0.1, Z_LIMIT + 0.1), ylabel="Standardised residual $z$")
    axis.legend(handles=legend_handles(labels), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8,
                borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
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
            lines.append(f"    omicron_ratio: {ratios[current_class]:.4f}  # fit_ratio.py: k_bar of run 2 (Omicron)")
            inserted.add(current_class)
    missing = set(ratios) - inserted
    if missing:
        raise ValueError(f"no duration line found for {sorted(missing)} in {source}")
    note = (f"# {target.name}: {source.name} with each class's omicron_ratio,\n"
            "# k_bar measured with Omicron in run 2 (fit_ratio.py). For the run that checks the correction:\n"
            "# make_injections.py --omicron-target injects at the optimal SNR target / omicron_ratio, so Omicron's\n"
            "# SNR should come out at the target (launch_all.sh ... target).\n#\n")
    target.write_text(note + "\n".join(lines) + "\n")


def classes_by_ratio(fits: dict) -> list:
    """Return the class names ordered by k_bar, highest first."""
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
        columns += " k_bar s_kapp s/k_bar z std    W      p     A2 (5%)"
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
    parser.add_argument("--corrected-config",
                        help="where to write the config with omicron_ratio (the first pipeline's k_bar)")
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
    figure(out_dir / "ratio_fit.png", names, residuals, args.pipeline)
    print_table(names, fits, args.pipeline)
    if args.corrected_config:
        ratios = {}
        for name in names:
            ratios[name] = fits[first][name]["r"]
        write_corrected_config(Path(args.config), Path(args.corrected_config), ratios)
        print("wrote", args.corrected_config)


if __name__ == "__main__":
    main()
