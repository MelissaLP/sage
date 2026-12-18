"""
One glitch's Omicron ratio kappa = Omicron SNR / optimal SNR expected without noise: the largest share of a
glitch's SNR that one Omicron tile captures. A prediction to compare with match_triggers.py's measurement, and a way
to see what sets kappa (README.md writes k_i for the measured ratio, k_bar for a class's).

Let h be the whitened glitch, scaled to unit norm. An Omicron tile is a complex sinusoid of frequency f0 with a
bisquare window in frequency, W(f) = (1 - ((f - f0) / Df)^2)^2 for |f - f0| < Df, Df = f0 sqrt(11) / Q (gwpy's and
Omicron's), at time t. Its two quadratures u, v are orthonormal, and the tile's SNR is the optimal SNR times
|z(t)| = sqrt(<u, h>^2 + <v, h>^2) = sqrt(2 / (N sum W^2)) |sum_f W(f) H(f) exp(2 pi i f t)|,
H = rfft(h), N samples (Parseval for a real series, with u of norm 1). Omicron reports its loudest tile, so

    kappa = max over Q, f0, t of |z|  <=  1   (Bessel's inequality).

Here Q, f0 and t are scanned finely (all samples in t), so this kappa is an upper bound of Omicron's: Omicron's tiles
are spaced so that a glitch identical to a tile loses at most 20% of its energy (mismatch-max = 0.2), so its kappa lies
between sqrt(0.8) = 0.89 times this one and this one.

Glitches are made and coloured exactly as make_injections.py makes them (GlitchPopulation.apply on zero noise,
optionally with a low-frequency cut ``--f-low`` before the SNR is set, as the training datasets' glitch_f_low),
then whitened with the same ASD.

Usage, from the SAGE repo root:
    python eucaif/omicron_calibration/tile_ratio.py --config eucaif/glitch_frames/sage_analytic_glitches_dense.yaml \
        --asd aligo_O3actual_L1.txt --per-class 40 --out tile_ratio.csv
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from sage.data.noise import GlitchPopulation, load_asd_txt, sample_synthetic_noise
from sage.data.noise.glitch_noise import _resample_asd

SAMPLE_RATE = 4096.0  # Hz: the glitches' content stays below 1 kHz, so Omicron's 16384 Hz changes nothing here
Q_RANGE = (3.3166, 150.0)  # omicron_production.ini
F_LOW = 10.0  # Hz, Omicron's lowest tile frequency
N_Q = 24
F_STEP = 1.01  # ratio between consecutive tile frequencies


def load_asd(spec: str):
    """Return an ASD for sample_synthetic_noise: a name as is, or a two-column text file as (freqs, values)."""
    if spec.endswith((".txt", ".dat")):
        return load_asd_txt(spec)  # zero below its first frequency, as v2's noise
    return spec


def whitened_glitches(population: GlitchPopulation, name: str, n: int, asd_spec, window: float, f_low,
                      generator: torch.Generator) -> tuple[torch.Tensor, dict]:
    """Return n unit-norm whitened glitches of a class, (n, window * fs), centred, and their parameters."""
    length = round(window * SAMPLE_RATE)
    _, asd = sample_synthetic_noise(window, [asd_spec], detectors=1, batch=1, sample_rate=SAMPLE_RATE, seed=0,
                                    is_asd=True, dtype=torch.float64)
    # on the series' frequency grid, as GlitchPopulation.apply resamples it
    asd = _resample_asd(torch.as_tensor(asd, dtype=torch.float64).reshape(1, -1), length // 2 + 1)[0]
    glitches, params = population.sample(name, n, generator=generator, dtype=torch.float64)
    events = [[dict(cls=name, time=window / 2, snr=1.0, glitch=glitches[i])] for i in range(n)]
    coloured = population.apply(torch.zeros(n, length, dtype=torch.float64), asd, events, f_low=f_low)
    white = torch.fft.rfft(coloured, dim=-1) / asd  # Omicron whitens with the noise's spectrum
    white[..., asd <= 0] = 0
    series = torch.fft.irfft(white, n=length, dim=-1)
    return series / series.norm(dim=-1, keepdim=True), {k: v.numpy() for k, v in params.items()}


def tile_ratio(series: torch.Tensor) -> torch.Tensor:
    """Return the largest |z| over Q, f0 and t of each unit-norm series, (n,)."""
    n, length = series.shape
    spectrum = torch.fft.rfft(series, dim=-1)  # (n, bins)
    frequencies = torch.fft.rfftfreq(length, d=1.0 / SAMPLE_RATE, dtype=torch.float64)
    best = torch.zeros(n, dtype=torch.float64)
    for q in np.geomspace(*Q_RANGE, N_Q):
        width_factor = math.sqrt(11.0) / q
        f_high = SAMPLE_RATE / 2 / (1 + width_factor)  # the tile stays below Nyquist
        centres = torch.tensor(np.exp(np.arange(math.log(F_LOW), math.log(f_high), math.log(F_STEP))))
        for chunk in centres.split(16):  # (n, 16, length) complex at a time: memory
            width = chunk[:, None] * width_factor
            x = (frequencies[None, :] - chunk[:, None]) / width
            window = torch.where(x.abs() < 1, (1 - x**2) ** 2, torch.zeros_like(x))  # (tiles, bins)
            norm = torch.sqrt(2.0 / (length * (window**2).sum(-1)))  # (tiles,)
            # sum over positive frequencies with exp(+2 pi i f t), every t at once: an inverse FFT of a one-sided
            # spectrum, times the length (torch's ifft divides by it)
            full = torch.zeros(n, len(chunk), length, dtype=torch.complex128)
            full[..., : spectrum.shape[-1]] = spectrum[:, None, :] * window[None]
            z = torch.fft.ifft(full, dim=-1).abs().amax(dim=-1) * length * norm[None]
            best = torch.maximum(best, z.amax(dim=-1))
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--asd", default="aLIGOZeroDetHighPower")
    parser.add_argument("--classes", nargs="*", help="default: every class of the config")
    parser.add_argument("--per-class", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--f-low", type=float, nargs="+", default=[0.0, F_LOW],
                        help="low-frequency cuts (Hz) applied before the SNR is set; 0 for none")
    parser.add_argument("--out", required=True, help="csv: class, f_low, r (kappa) and every parameter")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    asd_spec = load_asd(args.asd)
    rows = []
    for name in args.classes or list(config["classes"]):
        window = max(4.0, 2 * config["classes"][name].get("duration", 1.0))
        for f_low in [value or None for value in args.f_low]:  # 0: no cut, as the first calibration run
            population = GlitchPopulation(config, sample_rate=SAMPLE_RATE, f_low=f_low)  # caps GaussianBlip's tau
            generator = torch.Generator().manual_seed(args.seed)  # the same glitches for both cuts
            series, params = whitened_glitches(population, name, args.per_class, asd_spec, window, f_low, generator)
            ratios = tile_ratio(series).numpy()
            for i, ratio in enumerate(ratios):
                rows.append(dict(cls=name, f_low=f_low or 0.0, r=ratio, **{k: v[i] for k, v in params.items()}))
            print(f"{name:16s} f_low {f_low or 0:4.0f} Hz: r median {np.median(ratios):.2f}, "
                  f"16-84% {np.percentile(ratios, 16):.2f}-{np.percentile(ratios, 84):.2f}", flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
