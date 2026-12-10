# Omicron's SNR and SAGE's optimal SNR

Status, 10 December 2026: theory and model (Sections 2–4), the measurement with 300 glitches per class and the
corrections it gives (Section 5), now in SAGE as `GlitchPopulation`'s optional `omicron_ratio` (Section 6). **Still to
do:** the Omicron run that checks them (Section 7).

The measurement's scripts and data are in `eucaif/omicron_calibration/` (`Omicron_calibration.md`, `README.md`).

## 1. Why it matters

SAGE's glitch populations take their SNR distributions from Gravity Spy, and Gravity Spy's SNRs are Omicron's.
SAGE, like GWForge, uses them as *optimal* SNRs, the SNR a perfect matched filter would give. Omicron reports the
SNR of its loudest tile, which is smaller. So SAGE's glitches are fainter than the real glitches behind the same
numbers, and how much fainter depends on the class.

## 2. What Omicron measures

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

## 3. The model: r of one ideal tile

`eucaif/omicron_calibration/tile_ratio.py` computes, for each simulated glitch, the largest $|X_h|/\rho$ any tile
can reach. It assumes no noise and tiles placed anywhere (not on Omicron's grid).

**The whitened glitch.** SAGE makes the glitch $\tilde g(f)$ in strain, keeps only frequencies above $f_\text{low}$
if asked (`apply(..., f_low=...)`), and scales it so that its optimal SNR is

$$\rho^2 = 4\int_{f_\text{low}}^{\infty} \frac{|\tilde g(f)|^2}{S_n(f)}\, df ,$$

with $S_n$ the one-sided noise power spectral density. Whitening divides by $\sqrt{S_n}$: in the units where the
whitened noise has unit variance per sample, the whitened glitch $h[n]$, $n = 0, \dots, N-1$, has
$\lVert h\rVert^2 = \sum_n h[n]^2 = \rho^2$. As $r$ is a ratio we set $\rho = 1$: $h$ has unit norm.

**One tile, in the frequency domain.** Let $H_k$ be the discrete Fourier transform of $h$ at frequency
$f_k = k f_s/N$. A tile of frequency $\phi$, quality factor $Q$ and time $\tau$ is the complex series $g$ whose
transform is

$$G_k = W(f_k)\, e^{-2\pi i f_k \tau} \ \text{for } f_k > 0, \qquad G_k = 0 \ \text{otherwise},$$

with the bisquare window $W(f) = (1-((f-\phi)/\Delta f)^2)^2$ for $|f-\phi| < \Delta f = \phi\sqrt{11}/Q$, and 0
outside. Its real and imaginary parts, $g = u + i v$, are the two quadratures.

**Why $u$ and $v$ are orthogonal and of equal norm.** Parseval's theorem for the DFT is
$\sum_n a[n]\, b^*[n] = \frac{1}{N}\sum_k A_k B_k^*$. The transform of $g^*$ is $G^*_{-k}$, so
$\sum_n g[n]^2 = \frac{1}{N}\sum_k G_k G_{-k}$, which is 0 because $G$ has no negative frequencies. Expanding,
$\sum_n g^2 = \lVert u\rVert^2 - \lVert v\rVert^2 + 2i\langle u, v\rangle = 0$: the two quadratures have the same norm
and are orthogonal. Each has half the norm of $g$:

$$\lVert u\rVert^2 = \lVert v\rVert^2 = \tfrac{1}{2}\lVert g\rVert^2 = \frac{1}{2N}\sum_k W(f_k)^2 .$$

**The tile's coefficient.** With $u$ and $v$ scaled to unit norm, the glitch's coefficient is
$|X_h|^2 = \langle h, u\rangle^2 + \langle h, v\rangle^2 = |\langle h, g\rangle|^2 / \lVert u\rVert^2$, and Parseval
again gives

$$|X_h(\tau,\phi,Q)| = \sqrt{\frac{2}{N\sum_k W(f_k)^2}}\ \Big|\sum_{k} W(f_k)\, H_k\, e^{2\pi i f_k \tau}\Big| .$$

The sum over $k$ is an inverse FFT, so one FFT gives every $\tau$ on the sample grid at once. In this normalisation
the noise's coefficient has unit variance in each quadrature, as in Omicron's Eq. 2 (Section 2).

**The scan.** $Q$ takes 24 log-spaced values in 3.32–150 (Omicron's `q-range`), $\phi$ goes from 10 Hz in steps of
1% until the window reaches Nyquist, and $\tau$ takes every sample. Then

$$r_\text{model} = \max_{\tau,\,\phi,\,Q} |X_h(\tau,\phi,Q)| \le 1 .$$

- **Exact:** the bound (Bessel), and $r_\text{model} = 1$ for a glitch identical to a tile.
- **An upper bound of Omicron's r without noise:** the scan is much finer than Omicron's tiles (Section 2), so
  Omicron's $r$ lies between $\sqrt{0.8}\,r_\text{model} = 0.89\,r_\text{model}$ and $r_\text{model}$.
- **Not modelled:** noise, Omicron's own spectrum estimate and its clustering of tiles into triggers.
- **Checks:** a series that is itself a tile gives 1.0000; white noise of unit norm gives 0.04.

Each glitch is computed twice, with the same random parameters: without a low-frequency cut, as the calibration run
made them, and with $f_\text{low} = 10$ Hz, as SAGE's datasets do (`glitch_f_low: 10`).

## 4. From the model and the measurement to the correction

`eucaif/omicron_calibration/fit_corrections.py`, for each class $c$ with simulated glitches $i$:

1. **Measured r.** $r_{\text{meas},c}$ is the mean of the median ratios $\hat\rho/\rho$ in the SNR bins from 12 to
   200 (`Omicron_calibration.md`, "The fits, step by step").
2. **Efficiency.** How much of the ideal tile Omicron achieves, for the same glitches (no cut):
   $$\eta_c = \frac{r_{\text{meas},c}}{\operatorname{median}_i\, r_{\text{model},i}^{\,\text{no cut}}} .$$
   Expected between 0.89 and 1 (Section 3); noise can push it slightly above 1 for extended glitches.
3. **Correction for glitches above 10 Hz,** which the calibration run did not measure:
   $$r_c = \min\!\big(1,\ \eta_c \cdot \operatorname{median}_i\, r_{\text{model},i}^{\,10\,\text{Hz}}\big) .$$
   The minimum keeps the bound. **Assumption (untested until Section 7):** $\eta_c$ does not change with the cut,
   that is, Omicron's tiles lose the same share of the ideal tile with and without the energy below 10 Hz.
4. **A table where r depends on a parameter** $p$ (GaussianBlip and WhiteNoiseBurst, $p = \tau$). The range of $p$
   is cut into 8 log-spaced bins $B_k$; each bin with at least 3 glitches gives a point
   $$p_k = \exp\!\big(\operatorname{median}_{i\in B_k} \ln p_i\big), \qquad
   r_k = \min\!\big(1,\ \eta_c \cdot \operatorname{median}_{i\in B_k} r_{\text{model},i}^{\,10\,\text{Hz}}\big) .$$
   Log-spaced, not equal-count, bins, because $\tau$ is drawn uniformly and equal-count bins would leave its short end
   out.
5. **In SAGE** (Section 6), a glitch with parameter $p$ between $p_k$ and $p_{k+1}$ gets
   $$r(p) = r_k + (r_{k+1}-r_k)\,\frac{\ln p - \ln p_k}{\ln p_{k+1} - \ln p_k} ,$$
   and $r_1$ or $r_K$ beyond the ends. Its SNR drawn from `snr_range` is Omicron's, $\hat\rho$, and it is injected at
   the optimal SNR $\rho = \hat\rho / r$.

## 5. Results

### 5.1 The measurement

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

### 5.2 The model against the measurement
![measured r against predicted r](../../../docs/_static/omicron_snr/model_vs_measured.png)

With $\eta$ as defined in Section 4:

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
- **$\eta$ lies between 0.89 and 1.02,** as expected (Sections 2–3). Short broadband glitches lose 8–11% to the tile
  spacing. Extended ones lose nothing, probably because noise also lifts the loudest of their many tiles.
- **GaussianBlip's two groups come from energy below 10 Hz.** It is a positive pulse $e^{-(t/\tau)^2}$ with
  $\tau$ = 10–50 ms, whose spectrum is centred on 0 Hz. The calibration run set the SNR without a low-frequency
  cut, so the SNR also counts energy below 10 Hz, which no tile sees. Up to $\tau \approx$ 30 ms that energy is
  small and r is 0.98. Beyond it, r drops to 0.4 at 50 ms (grey points below). Above 10 Hz, as SAGE's datasets
  inject glitches (`glitch_f_low: 10`), r stays at 0.91–0.99.
- **WhiteNoiseBurst's spread comes from $\tau$.** A longer burst spreads over more tiles, so r falls from about
  0.6 to 0.44. Each burst is a different noise realisation, which adds about ±0.1 of scatter.

![r against tau](../../../docs/_static/omicron_snr/ratio_vs_parameter.png)

### 5.3 The corrections

From Section 4, with the measured r and the model above:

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


## 6. The correction in SAGE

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

These ratios assume the glitch is band-limited above 10 Hz before its SNR is set: `apply(..., f_low=10)`, or
`glitch_f_low: 10` in the dataset configs. All classes with their ratios are in
`eucaif/omicron_calibration/sage_dense_omicron.yaml`.

## 7. The check (to run)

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

## 8. Limitations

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
