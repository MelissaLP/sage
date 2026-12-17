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
standard deviation of z, q05, q95), ratio_fit.png (split violins of z per class, a half per pipeline, with each one's Shapiro-Wilk p), and with
``--corrected-config`` the config with an omicron_ratio per class.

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


def class_ratio(rows: pd.DataFrame) -> float:
    """Return a class's r from its matched rows (match_triggers.py's bins, plot_fits.py's mean)."""
    return class_r(class_summary(rows.reset_index(drop=True), float("nan"))["bins"])


def fit_spread(q: np.ndarray, rho: np.ndarray, r: float) -> float:
    """Return s_r maximising the likelihood of q_i ~ N(r, s_r^2 + 1 / rho_i^2), r fixed."""
    def negative_log_likelihood(log_spread: float) -> float:
        sigma = np.sqrt(np.exp(2 * log_spread) + 1 / rho**2)
        return -stats.norm.logpdf(q, r, sigma).sum()

    # bounded in log: s_r from 1e-4 (noise only) to 1 (the ratio itself)
    result = optimize.minimize_scalar(negative_log_likelihood, bounds=(math.log(1e-4), 0.0), method="bounded")
    return float(math.exp(result.x))


def normality(z: np.ndarray) -> dict:
    """Return Shapiro-Wilk's W and p and Anderson-Darling's A^2 and 5 % critical value, for N(0, 1) residuals z."""
    shapiro = stats.shapiro(z)
    anderson = stats.anderson(z, dist="norm")
    critical_5 = float(anderson.critical_values[list(anderson.significance_level).index(5.0)])
    return {"shapiro_w": float(shapiro.statistic), "shapiro_p": float(shapiro.pvalue),
            "anderson_a2": float(anderson.statistic), "anderson_critical_5": critical_5,
            "anderson_normal_5": bool(anderson.statistic < critical_5)}


def fit_class(rows: pd.DataFrame) -> tuple:
    """Return one class's fit (a dict for ratio_fit.json) and its residuals z."""
    r = class_ratio(rows)
    loud = rows[rows["omicron_snr"].notna() & (rows["optimal_snr"] >= R_FROM)]
    q = (loud["omicron_snr"] / loud["optimal_snr"]).to_numpy()
    rho = loud["optimal_snr"].to_numpy()
    kept = q <= Q_MAX
    q, rho = q[kept], rho[kept]
    spread = fit_spread(q, rho, r)
    z = (q - r) / np.sqrt(spread**2 + 1 / rho**2)
    fit = {"r": r, "s_r": spread, "s_r_over_r": spread / r, "n": len(q), "excluded_above_q_max": int((~kept).sum()),
           "z_mean": float(z.mean()), "z_std": float(z.std(ddof=1)), "skewness": float(stats.skew(z)),
           "q05": float(np.quantile(q, 0.05)), "q95": float(np.quantile(q, 0.95)), **normality(z)}
    return fit, z


def format_p(p_value: float) -> str:
    """Return a p-value short enough to print above a violin: two decimals, or its order of magnitude."""
    if p_value >= 0.01:
        return f"{p_value:.2f}"
    return f"$<10^{{{math.ceil(math.log10(p_value))}}}$"


def half_violin(axis, z: np.ndarray, position: float, side: int, colour: str) -> None:
    """Draw z's density as half a violin, left (side -1) or right (+1) of position, with its 16, 50, 84 % ticks."""
    clipped = np.clip(z, -Z_LIMIT, Z_LIMIT)
    body = axis.violinplot([clipped], positions=[position], widths=0.85, showextrema=False)["bodies"][0]
    vertices = body.get_paths()[0].vertices
    vertices[:, 0] = np.minimum(vertices[:, 0], position) if side < 0 else np.maximum(vertices[:, 0], position)
    body.set(facecolor=colour, edgecolor=colour, alpha=0.55, linewidth=0.8)
    for level, width in ((16, 0.6), (50, 1.4), (84, 0.6)):  # for N(0, 1): -1, 0, +1
        value = np.percentile(clipped, level)
        axis.plot([position, position + side * 0.32], [value, value], color=INK, lw=width)


def figure(path: Path, names: list, residuals: dict, fits: dict, labels: list) -> None:
    """Write split violins of z per class (one half per pipeline) with each pipeline's Shapiro-Wilk p above."""
    plt.rcParams.update(SCIENCE_STYLE)
    fig, axis = plt.subplots(figsize=(13, 4.6))
    for level, style in ((0, "--"), (-1, ":"), (1, ":"), (-2, ":"), (2, ":")):  # N(0, 1)'s median, 1 and 2 sigma
        axis.axhline(level, color=INK if level == 0 else "#999999", lw=0.7, ls=style, zorder=0)
    for position, name in enumerate(names):
        for number, label in enumerate(labels[:2]):
            side = -1 if number == 0 else 1
            half_violin(axis, residuals[label][name], position, side, PIPELINE_COLOURS[number])
            axis.text(position, Z_LIMIT + 1.0 - 0.6 * number, format_p(fits[label][name]["shapiro_p"]),
                      ha="center", va="bottom", fontsize=7)
    axis.set_xticks(range(len(names)), names, rotation=35, ha="right")
    axis.tick_params(axis="x", which="minor", bottom=False, top=False)
    for number, label in enumerate(labels[:2]):  # one row of p-values per pipeline, named left of the axes
        axis.text(-0.65, Z_LIMIT + 1.0 - 0.6 * number, f"{label} $p$", ha="right", va="bottom", fontsize=7)
    axis.set_yticks(np.arange(-4, 5, 2))  # none up in the rows of p-values
    axis.set(xlim=(-0.6, len(names) - 0.4), ylim=(-Z_LIMIT - 0.3, Z_LIMIT + 1.6),
             ylabel=f"Standardised residual $z$ (clipped at $\\pm{Z_LIMIT:g}$)")
    handles = [matplotlib.patches.Patch(color=colour, alpha=0.55, label=f"{label} (left)" if number == 0 else
                                        f"{label} (right)")
               for number, (label, colour) in enumerate(zip(labels, PIPELINE_COLOURS))]
    handles += [plt.Line2D([], [], color=INK, lw=1.4, label="Median; 16th, 84th percentiles (thin)"),
                plt.Line2D([], [], color=INK, lw=0.7, ls="--", label="$N(0, 1)$: 0, and $\\pm1$, $\\pm2$ (dotted)")]
    axis.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8)
    axis.text(1.0, 1.0, "Top rows: Shapiro-Wilk $p$ of each pipeline", transform=axis.transAxes, ha="right",
              va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def write_corrected_config(source: Path, target: Path, ratios: dict) -> None:
    """Copy the config with each class's omicron_ratio added after its duration line (keeping the comments)."""
    lines, current, inserted = [], None, set()
    for line in source.read_text().splitlines():
        lines.append(line)
        header = re.match(r"^  (\w+):\s*$", line)
        if header:
            current = header.group(1)
        if current in ratios and re.match(r"^    duration:", line):
            lines.append(f"    omicron_ratio: {ratios[current]:.4f}  # fit_ratio.py: r of run 2 (Omicron)")
            inserted.add(current)
    missing = set(ratios) - inserted
    if missing:
        raise ValueError(f"no duration line found for {sorted(missing)} in {source}")
    note = (f"# {target.name}: {source.name} with each class's omicron_ratio,\n"
            "# r measured with Omicron in run 2 (fit_ratio.py). For the run that checks the correction:\n"
            "# make_injections.py --omicron-target injects at the optimal SNR target / omicron_ratio, so Omicron's\n"
            "# SNR should come out at the target (launch_all.sh ... target).\n#\n")
    target.write_text(note + "\n".join(lines) + "\n")


def main() -> None:
    """Fit every class of every pipeline, write the results, the figure and the corrected config."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("matched", nargs="+", help="matched.csv of match_triggers.py, one per pipeline (at most 2)")
    parser.add_argument("--pipeline", nargs="+", required=True, help="the pipelines' names, in the same order")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="the run's population, copied for the correction")
    parser.add_argument("--corrected-config", help="where to write the config with omicron_ratio (first pipeline's r)")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    fits, residuals = {}, {}
    for path, label in zip(args.matched, args.pipeline):
        table = pd.read_csv(path)
        fits[label], residuals[label] = {}, {}
        for name in sorted(table["cls"].unique()):
            fits[label][name], residuals[label][name] = fit_class(table[table["cls"] == name])
    (out / "ratio_fit.json").write_text(json.dumps(fits, indent=1))

    first = args.pipeline[0]
    names = sorted(fits[first], key=lambda name: -fits[first][name]["r"])
    figure(out / "ratio_fit.png", names, residuals, fits, args.pipeline)
    print(f"{'class':19s}" + "".join(f" {label:>44s}" for label in args.pipeline))
    print(f"{'':19s}" + "   r     s_r  s_r/r  z std     W      p     A2 (5%)" * len(args.pipeline))
    for name in names:
        cells = [f"{f['r']:6.3f} {f['s_r']:6.3f} {f['s_r_over_r']:5.3f} {f['z_std']:5.2f} {f['shapiro_w']:6.3f} "
                 f"{f['shapiro_p']:6.1g} {f['anderson_a2']:5.2f} ({f['anderson_critical_5']:.2f})"
                 for f in (fits[label][name] for label in args.pipeline)]
        print(f"{name:19s} " + "   ".join(cells))
    if args.corrected_config:
        write_corrected_config(Path(args.config), Path(args.corrected_config),
                               {name: fits[first][name]["r"] for name in names})
        print("wrote", args.corrected_config)


if __name__ == "__main__":
    main()
