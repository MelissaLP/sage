# Calibrating SAGE's SNR against Omicron's

Status, 9 December 2026: 300 glitches per class. Each class has its own ratio $r$, the same at every SNR above 12,
from 0.95 (SineGaussian) down to 0.64 (ScatteredLight) and 0.5 (WhiteNoiseBurst). A quarter of the injections are
missed in every class, which is still unexplained. To run it, see [README.md](README.md).

## The question

SAGE takes its SNR distributions from Gravity Spy, whose SNRs are Omicron's, but uses them as optimal SNRs. Are the
two the same?

## What we expect

Let $h$ be the whitened glitch, in white noise of variance 1. Its optimal SNR is $\rho_\text{true} = \lVert h\rVert$.
Omicron projects the data onto tiles: sine-Gaussians $j$ with two orthogonal quadratures $u_j$ and $v_j$ of norm 1
(cosine and sine). Its SNR is that of the loudest tile. Without noise, with $\hat h = h/\lVert h\rVert$,

$$\rho_\text{Omicron} = r\,\rho_\text{true}, \qquad
r = \max_j \sqrt{\langle u_j,\hat h\rangle^2 + \langle v_j,\hat h\rangle^2} \le 1 .$$

- **The bound** is Bessel's inequality: a projection can't be longer than the vector.
- **$r$ depends on the glitch's shape, not on its SNR.** It is 1 only for a glitch identical to a tile.
- **For a sine-Gaussian, $r \ge \sqrt{0.8} = 0.89$:** Omicron's tile spacing (`mismatch-max = 0.2`) allows a loss of up to
  20% of the energy, if the glitch's $Q$ and frequency are in its range.
- **Approximate:** Omicron also estimates the noise spectrum from the data, and noise changes the SNR of each tile. As
  Omicron keeps the loudest one, noise tends to raise the SNR of faint glitches.

## What we did

| | |
|---|---|
| Glitches | 8 classes of `sage_analytic_glitches_dense.yaml`, 300 each (2400), optimal SNR log-uniform in 5–200 |
| Noise | Gaussian, with L1's O3 spectrum (LIGO-T2000012), frames of 1024 s at 16384 Hz, an injection every 16 s |
| Omicron | L1's production settings (`omicron_production.ini`), SNR threshold 5 |
| Matching | the loudest trigger within half the class's duration of the glitch (at least 0.25 s) |

Omicron made 15 553 triggers. A first look with 10 glitches per class (865 triggers) agreed with what follows.

## Results

Median $r$ by optimal SNR, for the glitches found. *Found* is the share of glitches with a trigger, and *noise* the
share of matches where nothing was injected. The power law is the least-squares fit
$\rho_\text{Omicron} = a\,\rho_\text{true}^{\,b}$ in log-log.

| Class | 5–8 | 8–12 | 12–20 | 20–40 | 40–80 | 80–200 | $r$ (12–200) | Power law | Found | Noise |
|---|---|---|---|---|---|---|---|---|---|---|
| SineGaussian | 1.01 | 0.96 | 0.96 | 0.95 | 0.95 | 0.95 | **0.95** | $0.99\,x^{0.99}$ | 0.77 | 0.30 |
| Tomte | 1.01 | 0.94 | 0.92 | 0.92 | 0.92 | 0.92 | **0.92** | $0.99\,x^{0.98}$ | 0.77 | 0.25 |
| Ringdown | 0.93 | 0.89 | 0.89 | 0.87 | 0.88 | 0.88 | **0.88** | $0.93\,x^{0.99}$ | 0.76 | 0.27 |
| GaussianBlip | 0.96 | 0.81 | 0.89 | 0.91 | 0.83 | 0.89 | **0.88** | $1.01\,x^{0.91}$ | 0.73 | 0.25 |
| KoiFish | 1.00 | 0.86 | 0.86 | 0.86 | 0.84 | 0.86 | **0.86** | $0.95\,x^{0.97}$ | 0.73 | 0.15 |
| Blip | 0.87 | 0.79 | 0.80 | 0.79 | 0.84 | 0.80 | **0.81** | $0.84\,x^{0.99}$ | 0.75 | 0.15 |
| ScatteredLight | 0.85 | 0.67 | 0.64 | 0.64 | 0.66 | 0.62 | **0.64** | $0.80\,x^{0.95}$ | 0.76 | 0.56 |
| WhiteNoiseBurst | 0.71 | 0.59 | 0.55 | 0.50 | 0.50 | 0.48 | **0.51** | $0.75\,x^{0.91}$ | 0.71 | 0.25 |

- **$r$ is a constant of each class**, as expected: above SNR 12 the medians vary by at most a few hundredths
  (`plot_fits.py`).
- **Use $r$, not the power law.** The fit includes every found glitch, also the faint ones that noise pushes up, and
  glitches matched to a noise trigger instead. Where $b$ is 0.91 it bends away from the medians: for GaussianBlip it
  gives 0.63 at SNR 200, where the median is 0.89.
- **The bound holds.** No median exceeds 1 above SNR 8. SineGaussian, which is a tile, gives 0.95, above the 0.89 that
  Omicron's tile spacing guarantees.
- **The faintest bin is biased upwards**, by noise (Limitations 3): 0.71–1.01 at SNR 5–8.
- **Complex glitches lose most.** Arches (0.64) and noise bursts (0.51) spread over many tiles, and Omicron reports only
  the loudest. WhiteNoiseBurst still falls slowly with SNR (0.55 → 0.48).
- **The noise column is understood.** 15 553 triggers in about 46 frames is 0.33 per second, so a ±0.25 s window catches
  one by chance with probability $1-e^{-0.33\times0.5}=0.15$: Blip's and KoiFish's 0.15. The other classes have wider
  windows (half their duration), up to ScatteredLight's 0.56.

## What it means

The correction is $\rho_\text{true} = \rho_\text{Omicron}/r$: Gravity Spy's SNRs should be multiplied by 1.05
(SineGaussian) to 1.23 (Blip), 1.56 (ScatteredLight) and 2.0 (WhiteNoiseBurst) before SAGE uses them as optimal SNRs.
An arch listed at SNR 12 should be simulated at 19; SAGE now uses 12. So SAGE's glitches are probably too faint, mostly ScatteredLight and
WhiteNoiseBurst. These are also trencadis's worst classes, so it may do better on real ones (untested).

## Limitations

1. **A quarter of the injections are missed in every class** (found 0.71–0.77), even though only 24% have an optimal
   SNR below 12. The share is the same for classes Omicron sees well and badly, and the classes are interleaved in
   every frame. So whole frames, or the ends of Omicron's segments, may be missing triggers. To check: the share found
   per frame and per SNR bin (`matched.csv`).
2. **Found also counts noise:** a missed glitch can be matched to a noise trigger, mostly for ScatteredLight, whose
   window is the widest. Omicron searches up to 8192 Hz; we will keep 10–1000 Hz.
3. **Faint glitches bias $r$ upwards:** near the threshold we only see those that noise helped. That is why $r$ is
   taken from SNR 12–200.
4. **Simulated shapes and Gaussian noise:** real glitches of a class may have another $r$.

## Next

The model of these ratios, the corrections and how SAGE applies them: `sage/data/noise/OMICRON_SNR.md`.

1. Find the missing quarter (Limitations 1).
2. Run the check of the corrections (`OMICRON_SNR.md`, Section 6).
3. Compare duration, bandwidth, $Q$ and frequencies too, for gengli 2.
4. Apply it to SAGE's populations, drawing $r$ from each class's measured values. Not during trencadis's phase 1: it
   would change the data between models.
