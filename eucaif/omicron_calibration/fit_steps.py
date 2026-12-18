"""
Show, class by class, how match_triggers.py fits Omicron's SNR (README.md, Section 5).

Three panels per class, from the same found glitches:
  1. every glitch: Omicron's SNR rho_hat against the optimal SNR rho, in log-log, with the two fits (the class's k_bar,
     rho_hat = k_bar rho, and the least-squares power law rho_hat = a rho**b) and Omicron's threshold rho_hat = 5;
  2. the ratio k = rho_hat / rho: the medians per SNR bin, k_bar and the power law (plot_fits.py's panel);
  3. the share of injections found per SNR bin, which shows where the threshold selects the glitches noise lifted.

--simulate draws a toy class instead of reading matched.csv, to show the fits on a known kappa (every glitch's
noise-free ratio, so k_bar = kappa). Per glitch, Omicron's tiles see the glitch with amplitude c_j kappa rho (c = 1
for the best tile, less for its neighbours) plus Gaussian noise in each quadrature, X_j = c_j kappa rho e^{i phase}
+ n_j with Var(Re n_j) = Var(Im n_j) = 1, so that |X_j|^2 has mean c_j^2 kappa^2 rho^2 + 2 (the whitening of
Robinet et al. 2020, Section 2). As Omicron (their Eq. 2), the SNR of a tile is sqrt(|X_j|^2 - 2), the trigger keeps
the loudest tile, and only triggers above 5 exist. A noise trigger also falls in the window with probability P_NOISE
(the noise column). The figure says it is simulated.

Usage, from the SAGE repo root:
    python eucaif/omicron_calibration/fit_steps.py --matched results/matched.csv --out-dir results/fit_steps
    python eucaif/omicron_calibration/fit_steps.py --simulate 0.8 --out-dir docs/_static/omicron_snr
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # after choosing the backend
import numpy as np
import pandas as pd
from match_triggers import SNR_EDGES, class_summary
from plot_fits import BLUE, GRID, INK, MUTED, ORANGE, SNR_FROM, class_k_bar, panel

THRESHOLD = 5.0  # Omicron's SNR threshold (omicron_production.ini)
N_TILES = 12  # tiles that see the glitch in the toy: the best one and its neighbours
P_NOISE = 0.25  # chance that a noise trigger falls in the matching window (README.md, Section 5, step 5)
NOISE_SCALE = 1.5  # noise triggers' SNR above the threshold: exponential with this mean (a guess, toy only)


def simulate(kappa: float, n_glitches: int, seed: int) -> pd.DataFrame:
    """Return a toy class in matched.csv's columns (cls, optimal_snr, omicron_snr; NaN if not found)."""
    rng = np.random.default_rng(seed)
    rho = np.exp(rng.uniform(np.log(SNR_EDGES[0]), np.log(SNR_EDGES[-1]), n_glitches))
    share = np.concatenate([np.ones((n_glitches, 1)), rng.uniform(0.3, 0.9, (n_glitches, N_TILES - 1))], axis=1)
    phase = rng.uniform(0, 2 * np.pi, (n_glitches, 1))
    tiles = share * kappa * rho[:, None] * np.exp(1j * phase)
    tiles = tiles + rng.normal(size=tiles.shape) + 1j * rng.normal(size=tiles.shape)
    tile_snr = np.sqrt(np.clip(np.abs(tiles) ** 2 - 2, 0, None))  # Omicron's estimator, 0 below |X|^2 = 2
    omicron = tile_snr.max(axis=1)
    noise = np.where(rng.uniform(size=n_glitches) < P_NOISE, THRESHOLD + rng.exponential(NOISE_SCALE, n_glitches), 0)
    omicron = np.maximum(omicron, noise)  # the loudest trigger in the window
    omicron = np.where(omicron >= THRESHOLD, omicron, np.nan)
    return pd.DataFrame(dict(cls=f"toy, $\\kappa$ = {kappa:g}", optimal_snr=rho, omicron_snr=omicron))


def every_glitch(axis, rows: pd.DataFrame, summary: dict) -> None:
    """Panel 1: rho_hat against rho, with both fits and the threshold."""
    found = rows[rows["omicron_snr"].notna()]
    axis.scatter(found["optimal_snr"], found["omicron_snr"], s=5, color="#b5b5b5", lw=0)
    snr = np.geomspace(SNR_EDGES[0], SNR_EDGES[-1], 100)
    fit, k_bar = summary["power_law"], class_k_bar(summary["bins"])
    axis.plot(snr, snr, color=MUTED, lw=1, ls="--")
    axis.plot(snr, k_bar * snr, color=INK, lw=2)
    axis.plot(snr, fit["a"] * snr ** fit["b"], color=ORANGE, lw=2)
    axis.axhline(THRESHOLD, color=MUTED, lw=1, ls=":")
    axis.set(xscale="log", yscale="log", ylim=(2, 300), ylabel="Omicron SNR $\\hat\\rho$")
    axis.set_title("1. every found glitch", fontsize=10, color=INK, loc="left")


def found_share(axis, summary: dict) -> None:
    """Panel 3: the share of injections with a trigger, per SNR bin."""
    for b in summary["bins"]:
        if b["found"] is not None:
            low, high = b["optimal_snr"]
            axis.bar(low, b["found"], width=high - low, align="edge", color=BLUE, edgecolor="white", lw=2)
    axis.set(xscale="log", ylim=(0, 1.05), ylabel="share found")
    axis.set_title("3. found by Omicron", fontsize=10, color=INK, loc="left")


def figure(path: Path, name: str, rows: pd.DataFrame, simulated: bool) -> None:
    """Write one class's three panels."""
    summary = class_summary(rows.reset_index(drop=True), contamination=float("nan"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    every_glitch(axes[0], rows, summary)
    panel(axes[1], name, summary, rows)
    axes[1].set(xscale="log", ylim=(0, 1.6), ylabel="$k = \\hat\\rho / \\rho$")
    k_bar = class_k_bar(summary["bins"])
    axes[1].set_title(f"2. the ratio, $\\bar k$ = {k_bar:.2f}", fontsize=10, color=INK, loc="left")
    found_share(axes[2], summary)
    for axis in axes:
        axis.set_xlabel("optimal SNR $\\rho$", fontsize=9, color=INK)
        axis.set_xticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"])
        axis.grid(color=GRID, lw=0.6)
        axis.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    handles = [
        plt.Line2D([], [], color="#b5b5b5", marker="o", ls="", ms=3, label="each found glitch"),
        plt.Line2D([], [], color=BLUE, marker="o", ls="", ms=6, label="median per SNR bin (16-84 %)"),
        plt.Line2D([], [], color=INK, lw=2, label=f"$\\bar k$ (mean of the medians above {SNR_FROM:g})"),
        plt.Line2D([], [], color=ORANGE, lw=2, label="power law, least squares in log-log"),
        plt.Line2D([], [], color=MUTED, lw=1, ls="--", label="Omicron = optimal"),
        plt.Line2D([], [], color=MUTED, lw=1, ls=":", label="threshold 5"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=8, frameon=False)
    title = f"SIMULATED {name}, {len(rows)} glitches (toy model, not Omicron)" if simulated else name
    fig.suptitle(title, x=0.01, y=0.9, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    """Write one figure per class."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matched", help="matched.csv of match_triggers.py")
    parser.add_argument("--simulate", type=float, help="instead, a toy class whose glitches all have this kappa")
    parser.add_argument("--n", type=int, default=300, help="glitches of the toy class")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.simulate is not None:
        rows = simulate(args.simulate, args.n, args.seed)
        figure(out / "fit_steps_simulated.png", rows["cls"][0], rows, simulated=True)
        return
    matched = pd.read_csv(args.matched)
    for name in sorted(matched["cls"].unique()):
        figure(out / f"fit_steps_{name}.png", name, matched[matched["cls"] == name], simulated=False)


if __name__ == "__main__":
    main()
