# Omicron's SNR and SAGE's optimal SNR

Status, 9 December 2026:
- The ratio r = Omicron SNR / optimal SNR has been measured for the eight dense classes, with 300 glitches each.
- An ideal-tile model explains it, including GaussianBlip's and WhiteNoiseBurst's spreads.
- The corrections are in SAGE: `GlitchPopulation`'s optional `omicron_ratio`.
- **Still to do:** the Omicron run that checks them (Section 6).

The measurement's scripts and data are in `eucaif/omicron_calibration/` (`Omicron_calibration.md`, `README.md`).

## 1. Why it matters

SAGE's glitch populations take their SNR distributions from Gravity Spy, and Gravity Spy's SNRs are Omicron's.
SAGE, like GWForge, uses them as *optimal* SNRs, the SNR a perfect matched filter would give. Omicron reports the
SNR of its loudest tile, which is smaller. So SAGE's glitches are fainter than the real glitches behind the same
numbers, and how much fainter depends on the class.

## 2. What we expect

We follow the notation of the Omicron paper (Robinet et al. 2020, SoftwareX 12, 100620, Section 2):

- $x^\text{wh}(t)$ is the whitened data. For pure noise its power spectral density is 2 at every frequency.
- A tile is a time $\tau$, a frequency $\phi$ and a quality factor $Q$. Its coefficient is the Q-transform
  (their Eq. 1)
  $$X^\text{wh}(\tau,\phi,Q) = \int x^\text{wh}(t)\, w(t-\tau,\phi,Q)\, e^{-2i\pi\phi t}\, dt ,$$
  with a window $w$ of duration $\sigma_t = Q/(\sqrt{8}\,\pi\phi)$. The paper calls $w$ Gaussian. gwpy's
  Q-transform and the Q-pipeline that Omicron's tiling follows (Chatterji 2005) use a bisquare window in frequency
  instead, and so does `tile_ratio.py`; the two shapes differ a little.
- The SNR of a tile (their Eq. 2) is $\hat\rho = \sqrt{|X^\text{wh}|^2 - 2}$, and 0 if $|X^\text{wh}|^2 < 2$. A trigger
  takes the $\hat\rho$ of its loudest tile.

Our own symbols: $h$ is the whitened glitch, $\rho$ its optimal SNR (what SAGE sets), and $X_h$ the coefficient of
the glitch alone. In this normalisation the noise's coefficient is $X_n = n_1 + i n_2$, with $n_1$ and $n_2$
independent and of variance 1 (so $\langle|X_n|^2\rangle = 2$, which Eq. 2 subtracts). The real and imaginary parts of
$w\,e^{-2i\pi\phi t}$ are then two orthogonal templates of unit norm, and $|X_h|$ is the length of the projection of
$h$ on their plane. On average over the noise, $\hat\rho^2 = |X_h|^2$ in each tile, so for a loud glitch, whose
loudest tile is the one that best matches it,

$$\hat\rho = r\,\rho, \qquad r = \max_{\tau,\,\phi,\,Q} \frac{|X_h(\tau,\phi,Q)|}{\rho} \le 1 .$$

The tiles' bisquare window is $W(f) = (1-((f-\phi)/\Delta f)^2)^2$, with $\Delta f = \phi\sqrt{11}/Q$.

- **The bound** is Bessel's inequality: a projection is never longer than the vector.
- **r depends on the shape, not on the SNR.** It equals 1 only for a glitch identical to a tile.
- **Omicron spaces its tiles** so that a glitch identical to some tile still loses at most 20% of its energy
  (`mismatch-max = 0.2`). Its r is therefore between $\sqrt{0.8} = 0.89$ times the r of the best possible tile
  and that r.
- **Omicron only sees what is above 10 Hz** (`frequency-range = 10 8192`). An optimal SNR that also counts
  energy below 10 Hz lowers r further.

## 3. The measurement

- **Glitches:** 300 per class of `eucaif/glitch_frames/sage_analytic_glitches_dense.yaml`, with optimal SNR
  log-uniform on 5–200.
- **Noise:** Gaussian, with L1's O3 spectrum (LIGO-T2000012).
- **Omicron:** L1's production settings.
- **Matching:** each glitch is matched to the loudest trigger within half its class's duration, and at least 0.25 s.

![Omicron SNR / optimal SNR per class](../../../docs/_static/omicron_snr/fits_300.png)

*Grey: each glitch found. Blue: median per SNR bin, with its 16–84% range. Black: r, the mean of the medians
above SNR 12. Orange: the least-squares power law. Below SNR 12 (shaded), noise pushes the ratio up, because near
the threshold Omicron only finds the glitches that noise made louder.*

- **For six classes r is one number,** the same at every SNR above 12: SineGaussian 0.95, Tomte 0.92, Ringdown
  0.88, KoiFish 0.86, Blip 0.81, ScatteredLight 0.64.
- **GaussianBlip has two groups,** most glitches at 0.9–1.0 and some at 0.3–0.5, at every SNR.
- **WhiteNoiseBurst is spread** over 0.35–0.7.
- **The power laws are misleading.** They fit every found glitch, including the faint ones that noise lifts, and
  they bend away from the medians: GaussianBlip's gives 0.63 at SNR 200, where the median is 0.89. Use r instead.

## 4. The model explains it

`eucaif/omicron_calibration/tile_ratio.py` computes the r of the best possible tile, scanning Q, $f_0$ and $t$
finely. It makes and colours the glitches exactly as the measurement did and whitens them with the same spectrum.
Two checks:
- a series that is itself a tile gives r = 1.0000;
- white noise gives 0.04.

![measured r against predicted r](../../../docs/_static/omicron_snr/model_vs_measured.png)

The efficiency $\eta$ is the measured r divided by the predicted r.

| Class | Measured r | Predicted, no cut | $\eta$ | Predicted, above 10 Hz |
|---|---|---|---|---|
| SineGaussian | 0.95 | 1.00 | 0.96 | 1.00 |
| Tomte | 0.92 | 0.97 | 0.95 | 0.97 |
| Ringdown | 0.88 | 0.90 | 0.98 | 0.90 |
| GaussianBlip | 0.88 | 0.97 | 0.91 | 0.98 |
| KoiFish | 0.86 | 0.93 | 0.92 | 0.93 |
| Blip | 0.81 | 0.91 | 0.89 | 0.91 |
| ScatteredLight | 0.64 | 0.64 | 1.01 | 0.64 |
| WhiteNoiseBurst | 0.51 | 0.50 | 1.02 | 0.50 |

- **The order of the classes is the model's.** Glitches whose energy spreads over many tiles lose most, because
  Omicron reports only the loudest tile.
- **$\eta$ lies between 0.89 and 1.02,** as expected (Section 2). Short broadband glitches lose 8–11% to the tile
  spacing. Extended ones lose nothing, probably because noise also lifts the loudest of their many tiles.
- **GaussianBlip's two groups come from energy below 10 Hz.** It is a positive pulse $e^{-(t/\tau)^2}$ with
  $\tau$ = 10–50 ms, whose spectrum is centred on 0 Hz. The calibration run set the SNR without a low-frequency
  cut, so the SNR also counts energy below 10 Hz, which no tile sees. Up to $\tau \approx$ 30 ms that energy is
  small and r is 0.98. Beyond it, r drops to 0.4 at 50 ms (grey points below). Above 10 Hz, as SAGE's datasets
  inject glitches (`glitch_f_low: 10`), r stays at 0.91–0.99.
- **WhiteNoiseBurst's spread comes from $\tau$.** A longer burst spreads over more tiles, so r falls from about
  0.6 to 0.44. Each burst is a different noise realisation, which adds about ±0.1 of scatter.

![r against tau](../../../docs/_static/omicron_snr/ratio_vs_parameter.png)

## 5. The correction in SAGE

`GlitchPopulation` (`glitch_population.py`) reads an optional `omicron_ratio` for each class.
- With it, the class's `snr_range` and `snr_index` describe Omicron's SNR, as Gravity Spy's do. Each glitch is
  injected at the optimal SNR $\hat\rho/r$.
- `params` carries both SNRs: `snr` (optimal, the one injected) and `snr_omicron`.
- Without the key nothing changes, so existing configs and datasets are untouched.

`r` is either a number or a table against one of the class's parameters. The table is interpolated linearly in
log(parameter) and held constant beyond its ends:

```yaml
omicron_ratio: 0.952
omicron_ratio: {parameter: tau, points: [[0.001859, 0.619], [0.002346, 0.596], [0.004717, 0.498], [0.007654, 0.485]]}
```

`eucaif/omicron_calibration/fit_corrections.py` computes the values: $r = \eta \times$ the predicted r above 10 Hz,
using each class's own $\eta$. Where the cut changes nothing, that is the measured r.

| Class | `omicron_ratio` | Optimal SNR / Omicron SNR |
|---|---|---|
| SineGaussian | 0.952 | 1.05 |
| Tomte | 0.92 | 1.09 |
| Ringdown | 0.88 | 1.14 |
| KoiFish | 0.855 | 1.17 |
| Blip | 0.807 | 1.24 |
| GaussianBlip | 0.896 → 0.828 for $\tau$ 12 → 45 ms | 1.12–1.21 |
| ScatteredLight | 0.64 | 1.56 |
| WhiteNoiseBurst | 0.619 → 0.485 for $\tau$ 1.9 → 7.7 ×10⁻³ s² | 1.6–2.1 |

These ratios assume the glitch is band-limited above 10 Hz before its SNR is set: `apply(..., f_low=10)`, or
`glitch_f_low: 10` in the dataset configs. All classes with their ratios are in
`eucaif/omicron_calibration/sage_dense_omicron.yaml`.

## 6. The check (to run)

Inject glitches at a *target Omicron SNR* (log-uniform on 5–200), each at the optimal SNR target / r, run Omicron,
and compare. If the correction is right, Omicron SNR / target is 1 above SNR 12 in every class, at every $\tau$.
At Livingston:

```
mkdir -p ~/GANs/omicron_check/logs && cp ~/GANs/omicron_calibration/aligo_O3actual_L1.txt ~/GANs/omicron_check/
cd ~/sage/eucaif/omicron_calibration
condor_submit run=$HOME/GANs/omicron_check per_class=300 config=eucaif/omicron_calibration/sage_dense_omicron.yaml "options=--f-low 10 --omicron-target" make_injections.sub
bash launch_omicron.sh ~/GANs/omicron_check
bash -c 'source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh; conda activate igwn; cd ~/sage; R=~/GANs/omicron_check; python eucaif/omicron_calibration/match_triggers.py --config eucaif/omicron_calibration/sage_dense_omicron.yaml --reference omicron_snr_target $R/injections/injections.csv "$R/omicron/triggers/*/*.h5" --out-dir $R/results && python eucaif/omicron_calibration/plot_fits.py $R/results/calibration.json --matched $R/results/matched.csv --x-label "target Omicron SNR" --out $R/results/fits.png'
```

The check also tests the model on its own: with `--f-low 10`, GaussianBlip's low group should be gone.

Results: *to add.*

## 7. Limitations

1. **A quarter of the injections were missed in every class** of the calibration run (found 0.71–0.77), more than
   the faint ones explain. Whole frames may lack triggers. Check this before trusting *found*; r itself, measured on
   the glitches found, is not affected (`Omicron_calibration.md`).
2. **Only medians were used for the fit.** `corrections/calibration_300.json` was rebuilt from the printed table.
   The full `calibration.json` and `matched.csv` are at Livingston, under `~/GANs/`. With `matched.csv`, the
   measured r against $\tau$ could be compared with the model's directly.
3. **WhiteNoiseBurst's table starts at $\tau$ = 1.9×10⁻³ s²** (its `tau` is in s², the envelope's width is
   $\sqrt{\tau/2}$). $\tau$ is drawn uniformly, so few bursts are shorter. Below that the table holds 0.62, where the
   model gives up to 0.9. Those glitches are made too loud, but they are rare.
4. **Gaussian noise and simulated shapes.** Real glitches of a class may have another r. Omicron's own spectrum
   estimate in real data adds more.
5. **One detector and one spectrum** (L1, O3). r depends on the spectrum through the whitening, most for glitches
   with low-frequency energy.
